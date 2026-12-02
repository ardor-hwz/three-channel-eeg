"""Run the frozen MPD-DF three-arm comparison on the common LOSO manifest."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

from sadt_baseline import CompactEEGNet, DEFAULT_RESULTS, freeze, select_threshold, summary_head


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "mpd"
SETTINGS = ROOT / "study" / "sadt.json"
RESULTS = DEFAULT_RESULTS.parent / "mpd_df_distillation_three_arm"
LEADS = (16, 23, 12)
DEV_OFFSETS = (1, 9, 18, 27)
SEEDS = (17, 29, 43)
TEACHER_SEED = 17
EPOCHS = 6
BATCH = 128
INFER_BATCH = 512
TEMPERATURE = 2.0
SOFT_WEIGHT = 0.5
ARMS = ("A", "B", "C")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest():
    info = read_json(DATA / "loso.json")
    with (DATA / info["rows"]).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 67820 or info["student_indices0"] != list(LEADS):
        raise ValueError("MPD-DF manifest differs from the frozen data")
    ids = np.array([int(row["release_id"]) for row in rows], dtype=np.int16)
    times = np.array([int(row["sample_start0"]) for row in rows], dtype=np.int64)
    parents = np.array([int(row["parent_sample_start0"]) for row in rows], dtype=np.int64)
    y = np.array([int(row["label"]) for row in rows], dtype=np.uint8)
    stage = np.array([int(row["stage"]) for row in rows], dtype=np.uint8)
    for column in (ids, parents, y, stage):
        if not np.all(column.reshape(-1, 10) == column[::10, None]):
            raise ValueError("Parent windows must have ten same-label rows")
    if not np.array_equal(times.reshape(-1, 10), parents[::10, None] + 1500 * np.arange(10)[None, :]):
        raise ValueError("Noncontiguous rows within a parent window")
    unique_ids = sorted(set(map(int, ids)))
    if unique_ids != [int(f["test_release_id"]) for f in info["splits"]] or len(unique_ids) != 37:
        raise ValueError("Outer folds disagree with the manifest")
    folds = []
    for ix, fold in enumerate(info["splits"]):
        sid = fold["test_release_id"]
        source = set(fold["source_release_ids"])
        dev = [unique_ids[(ix + offset) % len(unique_ids)] for offset in DEV_OFFSETS]
        fit = sorted(source - set(dev))
        if (source != set(unique_ids) - {sid} or len(fit) != 32 or sid in dev
                or list(np.bincount(y[ids == sid], minlength=2)) != [fold["test_alert"], fold["test_drowsy"]]):
            raise ValueError(f"Invalid outer/source split for ID {sid}")
        probes = [fit[i::3] for i in range(3)]
        teachers = [{"inner": i, "probe_ids": probe, "fit_ids": sorted(set(fit) - set(probe))}
                    for i, probe in enumerate(probes)]
        folds.append({"test_id": sid, "fit_ids": fit, "dev_ids": dev, "teachers": teachers})
    return rows, ids, times, parents, y, stage, folds


def protocol():
    sadt = read_json(SETTINGS)
    cnn = {key: sadt["cnn"][key] for key in ("temporal_filters", "spatial_multiplier", "temporal_kernel",
            "separable_kernel", "pool_factors", "dropout", "learning_rate", "weight_decay", "min_dev_auc_improvement")}
    return {"manifest": "evaluation.csv", "outer_folds": "loso.json",
            "release_ids": [f["test_release_id"] for f in read_json(DATA / "loso.json")["splits"]],
            "student_indices0": list(LEADS), "dev_offsets": list(DEV_OFFSETS), "teacher_seed": TEACHER_SEED,
            "teacher_inner_folds": 3, "temperature": TEMPERATURE, "soft_weight": SOFT_WEIGHT,
            "threshold_percent_grid": sadt["threshold_percent_grid"], "bootstrap": sadt["bootstrap"],
            "cnn": {**cnn, "seeds": list(SEEDS), "epochs": EPOCHS, "batch_size": BATCH,
                    "epoch_sampler": "one distinct random child per complete 30s parent per epoch"},
            "source_scaling": {"q": [0.005, 0.995], "row_stride": 8, "time_stride": 8,
                               "moments": "mean and population standard deviation after clipping"},
            "execution": {"device": "cuda", "dtype": "float32", "torch": torch.__version__,
                          "tf32": False, "cudnn_deterministic": True, "optimizer": "AdamW fused"}}


class Waveforms:
    def __init__(self, rows, ids, y):
        self.wide = np.empty((len(rows), 32, 384), dtype=np.float32)
        for sid in np.unique(ids):
            selection = np.flatnonzero(ids == sid)
            files = {rows[i]["waveform"] for i in selection}
            source_rows = [int(rows[i]["row0"]) for i in selection]
            if len(files) != 1 or source_rows != list(range(len(selection))):
                raise ValueError(f"Waveform mapping changed for ID {sid}")
            array = np.load(DATA / files.pop(), mmap_mode="r")
            if array.shape != (len(selection), 32, 384) or array.dtype != np.float32:
                raise ValueError(f"Waveform dimensions changed for ID {sid}")
            self.wide[selection[0]:selection[-1] + 1] = array
        self.device = torch.device("cuda")
        self.three = torch.from_numpy(np.ascontiguousarray(self.wide[:, LEADS, :])).to(self.device)
        self.labels = torch.as_tensor(y, dtype=torch.float32, device=self.device)

    def source_sample(self, rows, channels):
        if channels == 3:
            values = self.wide[rows[::8, None], LEADS, ::8]
        else:
            values = self.wide[rows[::8], :, ::8]
        return values.transpose(1, 0, 2).reshape(channels, -1)

    def source_stats(self, rows, channels):
        flat = self.source_sample(rows, channels)
        low, high = np.quantile(flat, (0.005, 0.995), axis=1)
        clipped = np.clip(flat, low[:, None], high[:, None])
        mean = clipped.mean(axis=1)
        std = clipped.std(axis=1)
        std[std == 0] = 1.0
        stats = np.stack((low, high, mean, std)).astype(np.float32)
        if not np.isfinite(stats).all():
            raise ValueError("Nonfinite source-only scaling")
        return stats

    def batch(self, ids, channels, stats):
        if channels == 3:
            x = self.three.index_select(0, torch.as_tensor(ids, device=self.device))
        else:
            x = torch.from_numpy(self.wide[ids]).to(self.device)
        low, high, center, scale = stats
        return (x.clamp(min=low, max=high) - center) / scale


def network(channels, seed, cnn, is_teacher):
    torch.manual_seed(seed)
    if is_teacher:
        common = CompactEEGNet(32, 384, cnn)
        if channels == 3:
            model = CompactEEGNet(3, 384, cnn)
            weights = common.state_dict()
            weights["spatial.weight"] = weights["spatial.weight"][:, LEADS, :] * np.sqrt(32 / 3)
            model.load_state_dict(weights)
        else:
            model = common
    else:
        model = CompactEEGNet(3, 384, cnn)
    torch.manual_seed(seed)
    return model.cuda()


@torch.inference_mode()
def score(model, data, rows, channels, stats):
    model.eval()
    return torch.cat([model(data.batch(rows[i:i + INFER_BATCH], channels, stats))
                      for i in range(0, len(rows), INFER_BATCH)]).cpu().numpy()


def train(data, y, ids, fit, dev, target_rows, channels, seed, config, stats, soft=None, *,
          auxiliary=None, student_model=None):
    is_teacher = dev is None
    cnn = config["cnn"]
    model = network(channels, seed, cnn, is_teacher) if student_model is None else student_model
    stats_gpu = torch.as_tensor(stats[:, None, :, None], device=data.device)
    parameters = list(model.parameters())
    if auxiliary is not None:
        targets, auxiliary_weight = auxiliary
        if targets.ndim != 2 or len(targets) != len(fit) or not np.isfinite(targets).all():
            raise ValueError("Summary targets must be finite and match the ordered training rows")
        targets = torch.as_tensor(targets, device=data.device, dtype=torch.float32)
        head = summary_head(model, targets)
        parameters += list(head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=cnn["learning_rate"], weight_decay=cnn["weight_decay"], fused=True)
    rng = np.random.default_rng(seed)
    by_parent = fit.reshape(-1, 10)
    positions = rng.random(by_parent.shape).argsort(axis=1)
    class_weights = len(fit) / (2 * np.bincount(y[fit], minlength=2))
    weights = torch.as_tensor(class_weights, dtype=torch.float32, device=data.device)
    soft_gpu = None if soft is None else torch.as_tensor(soft, dtype=torch.float32, device=data.device)
    best_auc, best_epoch = -np.inf, 0
    history, losses = [], []
    steps = 0
    if not is_teacher:
        dev_masks = [ids[dev] == gid for gid in np.unique(ids[dev])]

    for epoch in range(EPOCHS):
        model.train()
        selected = by_parent[np.arange(len(by_parent)), positions[:, epoch]]
        selected = rng.permutation(selected)
        loss_log = []
        for start in range(0, len(selected), BATCH):
            batch = selected[start:start + BATCH]
            indexing = torch.as_tensor(batch, device=data.device)
            label = data.labels[indexing]
            optimizer.zero_grad(set_to_none=True)
            wave = data.batch(batch, channels, stats_gpu)
            if auxiliary is None:
                logits = model(wave)
            else:
                embedding = model.encode(wave)
                logits = model.classify(embedding, wave)
            hard = F.binary_cross_entropy_with_logits(logits, label, weight=weights[label.long()])
            loss = hard
            if soft_gpu is not None:
                soft_loss = F.binary_cross_entropy_with_logits(logits / TEMPERATURE, soft_gpu[indexing])
                loss = (1 - SOFT_WEIGHT) * hard + SOFT_WEIGHT * TEMPERATURE**2 * soft_loss
            if auxiliary is not None:
                locations = torch.as_tensor(np.searchsorted(fit, batch), device=data.device)
                loss = loss + auxiliary_weight * F.mse_loss(head(embedding), targets[locations])
            loss.backward()
            optimizer.step()
            loss_log.append(loss.detach())
        steps += len(loss_log)
        losses.append(float(torch.stack(loss_log).mean().item()))
        if is_teacher:
            continue
        dev_p = expit(score(model, data, dev, channels, stats_gpu).astype(np.float64))
        auc = float(np.mean([roc_auc_score(y[dev][mask], dev_p[mask]) for mask in dev_masks]))
        history.append(auc)
        if auc > best_auc + cnn["min_dev_auc_improvement"]:
            best_auc, best_epoch = auc, epoch + 1
            best_dev = dev_p
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    threshold, dev_ba = 0.50, np.nan
    if not is_teacher:
        model.load_state_dict(best_state)
        threshold, dev_ba, _ = select_threshold(best_dev, y[dev], ids[dev], config)
    logits = score(model, data, target_rows, channels, stats_gpu)
    if not np.isfinite(logits).all() or not np.isfinite(losses).all():
        raise ValueError("Nonfinite scores or fit loss")
    result = {"logits": logits, "threshold": threshold, "dev_ba": dev_ba,
              "epoch": EPOCHS if is_teacher else best_epoch, "dev_auc_history": np.array(history),
              "loss_by_epoch": np.array(losses), "fit_steps": steps,
              "parameters": sum(value.numel() for value in model.parameters()), "stats": stats}
    if auxiliary is not None:
        result["auxiliary_parameters"] = sum(value.numel() for value in head.parameters())
    return result


def record(destination, result, indices, ids, times, y):
    temporary = destination.with_suffix(".part.npz")
    np.savez_compressed(temporary, **result, row_index=indices, release_id=ids[indices],
                        sample_start0=times[indices], label=y[indices])
    temporary.replace(destination)


def load_scores(path, indices, ids, times, y):
    with np.load(path) as stem:
        if (not np.array_equal(stem["row_index"], indices) or not np.array_equal(stem["release_id"], ids[indices])
                or not np.array_equal(stem["sample_start0"], times[indices]) or
                not np.array_equal(stem["label"], y[indices]) or not np.isfinite(stem["logits"]).all()):
            raise ValueError(f"Record differs from the intended row keys: {path}")
        return stem["logits"]


def teacher_file(sid, inner, channels):
    return RESULTS / "teachers" / f"test{sid:02}_inner{inner}_{channels}ch.npz"


def student_file(sid, seed, arm):
    return RESULTS / "students" / f"test{sid:02}_seed{seed}_{arm}.npz"


def fold_rows(ids, selected):
    return np.flatnonzero(np.isin(ids, selected))


def outer_fold(fold, data, ids, times, y, config):
    sid = fold["test_id"]
    fit = fold_rows(ids, fold["fit_ids"])
    dev = fold_rows(ids, fold["dev_ids"])
    test = np.flatnonzero(ids == sid)
    if all(student_file(sid, seed, arm).exists() for seed in SEEDS for arm in ARMS):
        return "reused"
    soft = {ch: np.full(len(y), np.nan, dtype=np.float32) for ch in (3, 32)}
    for part in fold["teachers"]:
        t_fit = fold_rows(ids, part["fit_ids"])
        probe = fold_rows(ids, part["probe_ids"])
        for ch in soft:
            path = teacher_file(sid, part["inner"], ch)
            if path.exists():
                logits = load_scores(path, probe, ids, times, y)
            else:
                result = train(data, y, ids, t_fit, None, probe, ch, TEACHER_SEED, config, data.source_stats(t_fit, ch))
                logits = result["logits"]
                record(path, result, probe, ids, times, y)
            if not np.isnan(soft[ch][probe]).all():
                raise ValueError("A training row has been scored more than once")
            soft[ch][probe] = expit(logits / TEMPERATURE)
    if any(not np.array_equal(np.flatnonzero(np.isfinite(values)), fit) for values in soft.values()):
        raise ValueError("Teacher targets must cover exactly the student's fit pool")
    stats = data.source_stats(fit, 3)
    for seed in SEEDS:
        for arm in ARMS:
            path = student_file(sid, seed, arm)
            if path.exists():
                load_scores(path, test, ids, times, y)
                continue
            target = {"A": None, "B": soft[3], "C": soft[32]}[arm]
            result = train(data, y, ids, fit, dev, test, 3, seed, config, stats, soft=target)
            record(path, result, test, ids, times, y)
    return "trained"


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    rows, ids, times, _, y, _, folds = manifest()
    config = protocol()
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "teachers").mkdir(exist_ok=True)
    (RESULTS / "students").mkdir(exist_ok=True)
    freeze(RESULTS / "config.json", config)
    freeze(RESULTS / "folds.json", folds)
    data = Waveforms(rows, ids, y)
    print(f"CUDA {torch.cuda.get_device_name()} | {len(y)} rows | {len(folds)} folds", flush=True)
    for i, fold in enumerate(folds, 1):
        clock = perf_counter()
        status = outer_fold(fold, data, ids, times, y, config)
        print(f"[{i}/{len(folds)}] ID {fold['test_id']:02} {status} {perf_counter() - clock:.1f}s", flush=True)


if __name__ == "__main__":
    main()
