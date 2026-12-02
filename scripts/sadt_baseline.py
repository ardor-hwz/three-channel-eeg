"""Train the SADT grouped LOSO baseline. Completed fits can be resumed."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parent / "results" / "sadt_direct_loso"


def load_data(config):
    waves, labels, ids, rows = [], [], [], []
    folder = Path(config["data_dir"])
    for sid in config["release_ids"]:
        with np.load(folder / f"{sid}.npz", allow_pickle=False) as item:
            wave = item["data"]
            label = item["labels"].reshape(-1)
        expected = (len(label), len(config["channel_order"]), config["sample_points"])
        if wave.shape != expected or not np.isfinite(wave).all():
            raise ValueError(f"Invalid waveforms for ID {sid}: {wave.shape}")
        if not np.array_equal(np.unique(label), [0, 1]):
            raise ValueError(f"ID {sid} does not have both binary labels")
        waves.append(wave)
        labels.append(label.astype(np.int64))
        ids.append(np.full(len(label), sid, dtype=np.int64))
        rows.append(np.arange(len(label), dtype=np.int64))
    y = np.concatenate(labels)
    if not np.array_equal(np.bincount(y, minlength=2), config["label_counts"]):
        raise ValueError("Data do not match the SADT unbalanced label counts")
    return np.concatenate(waves), y, np.concatenate(ids), np.concatenate(rows)


def make_splits(config, group, label):
    ids = config["release_ids"]
    folds = []
    for position, test_id in enumerate(ids):
        dev = sorted(ids[(position + offset) % len(ids)] for offset in config["dev_offsets_from_test_id"])
        train = [sid for sid in ids if sid != test_id and sid not in dev]
        if len(train) != 8 or len(dev) != 2 or test_id in dev:
            raise ValueError(f"Invalid train/development/test partition for {test_id}")
        fold = {"test_id": test_id, "train_ids": train, "dev_ids": dev}
        for part, part_ids in [("train", train), ("dev", dev), ("test", [test_id])]:
            counts = np.bincount(label[np.isin(group, part_ids)], minlength=2)
            fold[f"{part}_label_counts"] = counts.tolist()
        folds.append(fold)
    return folds


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Saved experiment differs: {path}")
        return
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def band_features(wave, config):
    settings = config["linear"]
    freqs, density = welch(
        wave, fs=config["sample_rate_hz"], window="hann",
        nperseg=settings["welch_samples"], noverlap=settings["welch_overlap"],
        detrend="constant", scaling="density", axis=-1,
    )
    df = freqs[1] - freqs[0]
    bands = [density[..., (freqs >= low) & (freqs < high)].sum(axis=-1) * df
             for low, high in settings["bands_hz"]]
    return np.log(np.maximum(np.stack(bands, axis=-1), 1e-24)).reshape(len(wave), -1)


def fit_linear(features, label, train, dev, test, weights, config):
    scaler = StandardScaler().fit(features[train])
    model = LogisticRegression(C=config["linear"]["C"], solver="lbfgs", max_iter=2000, tol=1e-7)
    model.fit(scaler.transform(features[train]), label[train], sample_weight=weights[label[train]])
    if np.any(model.n_iter_ >= model.max_iter):
        raise RuntimeError("Logistic regression reached its iteration cap")
    dev_scores = model.predict_proba(scaler.transform(features[dev]))[:, 1]
    test_scores = model.predict_proba(scaler.transform(features[test]))[:, 1]
    return dev_scores, test_scores, {"parameters": model.coef_.size + 1, "iterations": int(model.n_iter_[0])}


class CompactEEGNet(nn.Module):
    """EEGNet-style shared temporal and spatial filters with a separable second block."""

    def __init__(self, channels, samples, settings):
        super().__init__()
        filters = settings["temporal_filters"]
        self.spatial_multiplier = settings["spatial_multiplier"]
        width = filters * self.spatial_multiplier
        kernel = settings["temporal_kernel"]
        temporal = nn.Conv1d(1, filters, kernel, bias=False)
        self.temporal_weight = temporal.weight
        self.temporal_padding = kernel // 2
        # The two linear filters commute. Project the electrodes first, then
        # apply the shared temporal kernels, and normalize the joint outputs.
        self.spatial = nn.Conv1d(channels, width, 1, bias=False)
        pool1, pool2 = settings["pool_factors"]
        separable = settings["separable_kernel"]
        dropout = settings["dropout"]
        self.blocks = nn.Sequential(
            nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, pool1)), nn.Dropout(dropout),
            nn.Conv2d(width, width, (1, separable), padding=(0, separable // 2), groups=width, bias=False),
            nn.Conv2d(width, width, 1, bias=False),
            nn.BatchNorm2d(width), nn.ELU(), nn.AvgPool2d((1, pool2)), nn.Dropout(dropout),
        )
        self.readout = nn.Linear(width * (samples // pool1 // pool2), 1)

    def encode(self, wave):
        spatial = self.spatial(wave).unsqueeze(2).contiguous(memory_format=torch.channels_last)
        kernels = self.temporal_weight.repeat_interleave(self.spatial_multiplier, dim=0).unsqueeze(2)
        joint = F.conv2d(spatial, kernels, padding=(0, self.temporal_padding), groups=spatial.shape[1])
        return self.blocks(joint).flatten(1)

    def forward(self, wave):
        return self.classify(self.encode(wave), wave)

    def classify(self, embedding, wave):
        return self.readout(embedding).squeeze(1)


def summary_head(model, targets):
    # Keep the paired dropout stream independent of the additional linear head.
    with torch.random.fork_rng(devices=[]):
        return nn.Linear(model.readout.in_features, targets.shape[1]).to(targets.device)


@torch.inference_mode()
def infer(model, x, batch_size, temperature=1.0):
    model.eval()
    return torch.cat([(model(batch) / temperature).sigmoid() for batch in x.split(batch_size)]).cpu().numpy().astype(np.float64)


def fit_cnn(data, label, groups, train, dev, test, weights, seed, config, device, *,
            distillation=None, export_temperature=None, ranking=None, auxiliary=None,
            source_standardize=True, student_model=None):
    settings = config["cnn"]
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    if student_model is None:
        student_model = CompactEEGNet(data.shape[1], data.shape[2], settings)
    model = student_model.to(device=device, dtype=torch.float32)
    parts = [data[mask] for mask in (train, dev, test)]
    if source_standardize:
        mean = parts[0].mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        std = parts[0].std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
        std[std == 0] = 1.0
        parts = [(part - mean) / std for part in parts]
    x_train, x_dev, x_test = [torch.as_tensor(part, device=device) for part in parts]
    del parts
    y_train = torch.as_tensor(label[train], device=device, dtype=torch.float32)
    w_train = torch.as_tensor(weights[label[train]], device=device, dtype=torch.float32)
    if distillation is not None:
        soft_targets, temperature, soft_weight = distillation
        if len(soft_targets) != len(y_train):
            raise ValueError("Soft labels must match the ordered training rows")
        y_soft = torch.as_tensor(soft_targets, device=device, dtype=torch.float32)
    if ranking is not None:
        pair_mask, teacher_logits, temperature, soft_weight = ranking
        if distillation is not None or pair_mask.shape != (len(y_train), len(y_train)) or teacher_logits.shape != y_train.shape:
            raise ValueError("Pairwise targets must match the training rows and use a single distillation loss")
        pair_mask = torch.as_tensor(pair_mask, device=device, dtype=torch.bool)
        teacher_logits = torch.as_tensor(teacher_logits, device=device, dtype=torch.float32)
        pair_history = []
    y_dev, g_dev = label[dev], groups[dev]
    dev_masks = [g_dev == sid for sid in np.unique(g_dev)]
    parameters = list(model.parameters())
    if auxiliary is not None:
        targets, auxiliary_weight = auxiliary
        if targets.ndim != 2 or len(targets) != len(y_train) or not np.isfinite(targets).all():
            raise ValueError("Summary targets must be finite and match the ordered training rows")
        targets = torch.as_tensor(targets, device=device, dtype=torch.float32)
        head = summary_head(model, targets)
        parameters += list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch_size = settings["batch_size"]
    best_auc = -np.inf
    best_epoch = 0
    dev_history = []
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        batches = torch.randperm(len(x_train), generator=shuffle).to(device).split(batch_size)
        if ranking is not None:
            counts = []
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            wave = x_train[batch]
            if auxiliary is None:
                logits = model(wave)
            else:
                embedding = model.encode(wave)
                logits = model.classify(embedding, wave)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[batch], weight=w_train[batch])
            if auxiliary is not None:
                loss = loss + auxiliary_weight * F.mse_loss(head(embedding), targets[batch])
            if distillation is not None:
                soft_loss = F.binary_cross_entropy_with_logits(logits / temperature, y_soft[batch])
                loss = (1 - soft_weight) * loss + soft_weight * temperature**2 * soft_loss
            if ranking is not None:
                selected = pair_mask[batch[:, None], batch[None, :]]
                count = selected.sum()
                counts.append(count)
                targets = teacher_logits[batch]
                soft_pairs = ((targets[:, None] - targets[None, :]) / temperature).sigmoid()
                student_pairs = (logits[:, None] - logits[None, :]) / temperature
                pair_bce = F.binary_cross_entropy_with_logits(student_pairs, soft_pairs, reduction="none")
                pair_loss = (pair_bce * selected).sum() / count.clamp_min(1)
                mix = (count > 0).to(logits.dtype) * soft_weight
                loss = (1 - mix) * loss + mix * temperature**2 * pair_loss
            loss.backward()
            optimizer.step()
        dev_scores = infer(model, x_dev, batch_size)
        if ranking is not None:
            observed = torch.stack(counts)
            pair_history.append({"pairs": int(observed.sum().item()),
                                 "empty_batches": int((observed == 0).sum().item()), "batches": len(counts)})
        auc = float(np.mean([roc_auc_score(y_dev[m], dev_scores[m]) for m in dev_masks]))
        dev_history.append(auc)
        if auc > best_auc + settings["min_dev_auc_improvement"]:
            best_auc, best_epoch = auc, epoch
            best_dev_scores = dev_scores
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch - best_epoch >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    test_scores = infer(model, x_test, batch_size)
    metadata = {
        "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch,
        "epochs_run": epoch, "dev_auc_by_epoch": dev_history,
        "device": str(next(model.parameters()).device), "dtype": str(next(model.parameters()).dtype),
    }
    if export_temperature is not None:
        metadata["soft_scores"] = infer(model, x_test, batch_size, export_temperature)
    if ranking is not None:
        metadata["pair_history"] = pair_history
    if auxiliary is not None:
        metadata["auxiliary_parameters"] = sum(p.numel() for p in head.parameters())
    return best_dev_scores, test_scores, metadata


def threshold_grid(config):
    first, last, step = config["threshold_percent_grid"]
    grid = sorted(range(first, last + 1, step), key=lambda value: (abs(value - 50), value))
    return np.asarray(grid, dtype=np.float64) / 100


def best_threshold(thresholds, macro_ba):
    best = np.flatnonzero(macro_ba >= macro_ba.max() - 1e-12)[0]
    return float(thresholds[best]), float(macro_ba[best])


def select_threshold(scores, label, groups, config):
    thresholds = threshold_grid(config)
    predicted = scores[:, None] >= thresholds
    ba, auc = [], []
    for sid in np.unique(groups):
        subject = groups == sid
        pos = subject & (label == 1)
        neg = subject & (label == 0)
        ba.append((predicted[pos].mean(axis=0) + (~predicted[neg]).mean(axis=0)) / 2)
        auc.append(roc_auc_score(label[subject], scores[subject]))
    threshold, macro_ba = best_threshold(thresholds, np.mean(ba, axis=0))
    return threshold, macro_ba, float(np.mean(auc))


def fit_path(result, family, channels, sid, seed):
    suffix = "" if seed is None else f"_seed{seed}"
    return result / "fits" / f"{family}_{channels:02d}_id{sid:02d}{suffix}.npz"


def train(config, results, channels_to_run, families):
    wave, label, groups, rows = load_data(config)
    folds = make_splits(config, groups, label)
    results.mkdir(parents=True, exist_ok=True)
    (results / "fits").mkdir(exist_ok=True)
    freeze(results / "config.json", config)
    freeze(results / "splits.json", folds)
    device = torch.device(config["execution"]["device"])
    threads = config["execution"]["cpu_threads"]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    for channels in channels_to_run:
        montage = config["montages"][str(channels)]
        indices = montage["indices"]
        if len(indices) != channels or len(set(indices)) != channels:
            raise ValueError(f"Invalid montage {channels}")
        if "electrodes" in montage and montage["electrodes"] != [config["channel_order"][i] for i in indices]:
            raise ValueError(f"Electrodes and indices disagree for {channels} channels")
        selected = np.ascontiguousarray(wave[:, indices, :], dtype=np.float32)
        features = band_features(selected, config) if "linear" in families else None
        for family in families:
            seeds = [None] if family == "linear" else config["cnn"]["seeds"]
            for fold in folds:
                sid = fold["test_id"]
                train_mask = np.isin(groups, fold["train_ids"])
                dev = np.isin(groups, fold["dev_ids"])
                test = groups == sid
                weights = train_mask.sum() / (2 * np.bincount(label[train_mask], minlength=2))
                for seed in seeds:
                    path = fit_path(results, family, channels, sid, seed)
                    if path.exists():
                        continue
                    start = perf_counter()
                    if family == "linear":
                        with threadpool_limits(limits=threads):
                            dev_scores, scores, meta = fit_linear(features, label, train_mask, dev, test, weights, config)
                    else:
                        dev_scores, scores, meta = fit_cnn(selected, label, groups, train_mask, dev, test, weights, seed, config, device)
                    threshold, dev_ba, dev_auc = select_threshold(dev_scores, label[dev], groups[dev], config)
                    meta.update({
                        "family": family, "channels": channels, "test_id": sid, "seed": seed,
                        "threshold": threshold, "dev_macro_ba": dev_ba, "dev_macro_auroc": dev_auc,
                        "training_class_weights": weights.tolist(), "fit_seconds": perf_counter() - start,
                    })
                    temporary = path.with_suffix(".tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, score=scores, label=label[test], row=rows[test],
                                            release_id=groups[test], metadata=json.dumps(meta))
                    temporary.replace(path)
                    print(f"Saved {path.stem}, {meta['fit_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE.parent / "study" / "sadt.json")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--channels", nargs="+", type=int, choices=[1, 3, 5, 30], default=[30, 1, 3, 5])
    parser.add_argument("--families", nargs="+", choices=["linear", "cnn"], default=["linear", "cnn"])
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    train(config, args.results, args.channels, args.families)


if __name__ == "__main__":
    main()
