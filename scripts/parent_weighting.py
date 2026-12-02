"""Teacher-guided segment weighting with parent-window logit pooling."""
import argparse
from collections import defaultdict
import csv
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F

import mpd_distillation as mpd
import mpd_students as stage
from sadt_baseline import freeze
from metrics import score_metrics, summarize, write_csv

ROOT = mpd.RESULTS.parent / "mpd_df_parent_weighted_training"
ARMS = ("U", "N", "W", "P")
BATCH_PARENTS = 64
PERM_SEED = 20261129
CONTRASTS = (("W", "N"), ("W", "P"), ("W", "U"), ("N", "U"))


def top_mass(logits, label):
    support = logits.reshape(-1, 10) * (2 * label.astype(np.float64)[:, None] - 1)
    cut = np.partition(support, 7, axis=1)[:, 7:8]
    above, equal = support > cut, support == cut
    slots = 3 - above.sum(axis=1, keepdims=True)
    mass = above + equal * (slots / equal.sum(axis=1, keepdims=True))
    return mass, (equal.sum(axis=1) > slots[:, 0]), (np.diff(np.sort(support), axis=1) == 0).any(axis=1)


def make_permutations(ids, starts, *, seed=PERM_SEED):
    positions = np.arange(10)
    perms = []
    for sid, start in zip(ids, starts):
        rng = np.random.default_rng([seed, int(sid), int(start)])
        while True:
            p = rng.permutation(10)
            if np.all(p != positions):
                perms.append(p)
                break
    return np.array(perms)


def parent_loss(logits, weights, labels, class_weights):
    pooled = (logits.reshape(-1, 10) * weights).sum(dim=1)
    return F.binary_cross_entropy_with_logits(pooled, labels, weight=class_weights[labels.long()])


class Experiment(stage.Experiment):
    def __init__(self):
        self.results = ROOT
        for directory in ("students", "calibration", "teachers", "weights"):
            (ROOT / directory).mkdir(parents=True, exist_ok=True)
        self.rows, self.ids, self.times, self.parents, self.y, _, self.folds = mpd.manifest()
        self.config = mpd.protocol()
        self.unique_ids = self.config["release_ids"]
        self.groups, self.plan = stage.contexts(self.unique_ids)
        self.waves = self.segment = None
        self.contexts = [(f"test{p['test_id']:02}", p, True) for p in self.folds]
        self.contexts.extend((name, part, False) for name, part in self.plan.items())
        splits = {"outer": self.folds, "group_ids": self.groups, "calibration": self.plan}
        freeze(ROOT / "splits.json", splits)
        freeze(ROOT / "config.json", {"cnn": self.config["cnn"], "teacher_seed": mpd.TEACHER_SEED,
               "derangement_seed": PERM_SEED,
               "student_arms": list(ARMS), "parent_batch": BATCH_PARENTS,
               "student_epochs": mpd.EPOCHS, "optimizer": "AdamW fused fp32, deterministic cuDNN, TF32 off",
               "representation": "segment-normalized compact CNN; single-segment selection and inference",
               "loss": "class-balanced BCE of weighted mean logit, one loss per parent",
               "weights": "N/W (1+fractional top3 label-support membership)/13; P permutes W by stable parent key",
               "overlap": "sum of minimum fractional memberships divided by three",
               "bootstrap": self.config["bootstrap"], "threshold_grid": self.config["threshold_percent_grid"]})
        if len(set(zip(self.ids[::10], self.parents[::10]))) * 10 != len(self.y):
            raise ValueError("Duplicate parent key")
        self.perms = make_permutations(self.ids[::10], self.parents[::10])

    def ranks(self, name, part, outer, seed):
        fit = mpd.fold_rows(self.ids, part["fit_ids"])
        scores = np.full((2, len(fit)), np.nan, dtype=np.float32)
        for fold in part["teachers"]:
            train_ids, probe_ids = map(set, (fold["fit_ids"], fold["probe_ids"]))
            if train_ids & probe_ids or train_ids | probe_ids != set(part["fit_ids"]):
                raise ValueError(f"Invalid teacher split: {name}")
            probe = mpd.fold_rows(self.ids, list(probe_ids))
            pos = np.searchsorted(fit, probe)
            if np.isfinite(scores[:, pos]).any():
                raise ValueError("Duplicate teacher probe")
            for i, ch in enumerate((3, 32)):
                inner = fold["inner"]
                path = (mpd.teacher_file(part["test_id"], inner, ch) if outer else
                        stage.RESULTS / "teachers" / f"{name}_inner{inner}_{ch}ch.npz")
                if seed != mpd.TEACHER_SEED or not path.exists():
                    path = ROOT / "teachers" / f"{name}_inner{inner}_{ch}ch_seed{seed}.npz"
                if not path.exists():
                    train = mpd.fold_rows(self.ids, list(train_ids))
                    data = self.data("raw")
                    result = mpd.train(data, self.y, self.ids, train, None, probe, ch, seed,
                                       self.config, data.source_stats(train, ch))
                    mpd.record(path, result, probe, self.ids, self.times, self.y)
                scores[i, pos] = self.read(path, probe)
        if not np.isfinite(scores).all():
            raise ValueError("Incomplete teacher probes")
        return [top_mass(s, self.y[fit[::10]]) for s in scores]

    def calculate_weights(self):
        rows = []
        def collect(name, fit, metrics):
            for sid in np.unique(self.ids[fit]):
                for label in ("all", "alert", "drowsy"):
                    mask = self.ids[fit] == sid
                    if label != "all":
                        mask &= self.y[fit] == int(label == "drowsy")
                    rows.append(dict(context=name, release_id=int(sid), label=label, windows=int(mask.sum()),
                                     **{k: float(v[mask].mean()) for k, v in metrics.items()}))
        for name, part, outer in self.contexts:
            fit = mpd.fold_rows(self.ids, part["fit_ids"])[::10]
            (n, ncut, ntie), (w, wcut, wtie) = self.ranks(name, part, outer, mpd.TEACHER_SEED)
            permuted = np.take_along_axis(w, self.perms[fit // 10], axis=1)
            weights = np.stack([np.full_like(n, .1), (1+n)/13, (1+w)/13, (1+permuted)/13]).astype("f4")
            path = ROOT / "weights" / f"{name}.npz"
            tmp = path.with_suffix(".part.npz")
            np.savez_compressed(tmp, rows=fit, weights=weights)
            tmp.replace(path)
            collect(name, fit, {"overlap": np.minimum(n,w).sum(axis=1)/3, "different": (n!=w).any(axis=1),
                    "N_boundary_tie": ncut, "W_boundary_tie": wcut, "N_any_tie": ntie, "W_any_tie": wtie,
                    "P_changed_segments": (w!=permuted).mean(axis=1), "P_changed_windows": (w!=permuted).any(axis=1)})
        write_csv(ROOT / "ranking_by_context_id.csv", rows)
        # Equal subject weight; aggregate repeated contexts within each subject first.
        def aggregate(rows, path):
            keys = list(rows[0])[4:]
            out = []
            for label in ("all", "alert", "drowsy"):
                people = defaultdict(list)
                for row in rows:
                    if row["label"] == label:
                        people[row["release_id"]].append([row[k] for k in keys])
                out.append(dict(label=label, n_people=len(people), **dict(zip(keys, np.mean(
                    [np.mean(group, axis=0) for group in people.values()], axis=0)))))
            write_csv(path, out)
            print(path.name, out, flush=True)
        aggregate(rows, ROOT / "ranking.csv")

    def train_one(self, view, fit, dev, target, weights, seed):
        started = perf_counter()
        cnn = self.config["cnn"]
        model = mpd.network(3, seed, cnn, False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cnn["learning_rate"], weight_decay=cnn["weight_decay"], fused=True)
        parents = fit.reshape(-1, 10)
        labels = self.y[parents[:,0]]
        class_weights = torch.as_tensor(len(labels)/(2*np.bincount(labels)), device=view.device, dtype=torch.float32)
        label = torch.as_tensor(labels, device=view.device, dtype=torch.float32)
        weight = torch.as_tensor(weights, device=view.device)
        masks = [self.ids[dev] == sid for sid in np.unique(self.ids[dev])]
        rng = np.random.default_rng(seed)
        history, losses = [], []
        best = -np.inf
        for epoch in range(mpd.EPOCHS):
            model.train()
            order = rng.permutation(len(parents))
            batch_losses = []
            for start in range(0, len(order), BATCH_PARENTS):
                indices = order[start:start+BATCH_PARENTS]
                batch = parents[indices].ravel()
                ix = torch.as_tensor(indices, device=view.device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(view.batch(batch, 3, None))
                loss = parent_loss(logits, weight[ix], label[ix], class_weights)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.detach())
            losses.append(torch.stack(batch_losses).mean().item())
            scores = mpd.score(model, view, dev, 3, None)
            auc = np.mean([roc_auc_score(self.y[dev][m], scores[m]) for m in masks])
            history.append(auc)
            if auc > best + cnn["min_dev_auc_improvement"]:
                best, best_epoch = auc, epoch+1
                state = {k: v.detach().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(state)
        logits = mpd.score(model, view, target, 3, None)
        if not np.isfinite(logits).all() or not np.isfinite(losses).all():
            raise ValueError("Nonfinite training result")
        return dict(logits=logits, epoch=best_epoch, dev_auc_history=history, loss_by_epoch=losses,
                    parent_batch=BATCH_PARENTS, last_batch=len(parents)%BATCH_PARENTS or BATCH_PARENTS,
                    fit_parents=len(parents), fit_steps=mpd.EPOCHS*((len(parents)+BATCH_PARENTS-1)//BATCH_PARENTS),
                    fit_seconds=perf_counter()-started)

    def run(self):
        for name, part, outer in self.contexts:
            fit, dev = [mpd.fold_rows(self.ids, part[k]) for k in ("fit_ids","dev_ids")]
            target = mpd.fold_rows(self.ids, [part["test_id"]] if outer else part["probe_ids"])
            if np.intersect1d(fit,dev).size or np.intersect1d(np.union1d(fit,dev),target).size:
                raise ValueError("Overlapping fit/dev/scoring pools")
            with np.load(ROOT/"weights"/f"{name}.npz") as saved:
                if not np.array_equal(saved["rows"], fit[::10]):
                    raise ValueError(f"Parent weights do not match the training windows for {name}")
                weights = saved["weights"]
            for seed in mpd.SEEDS:
                for i,arm in enumerate(ARMS):
                    path = stage.case_path(ROOT / ("students" if outer else "calibration"), name, seed, "norm", arm)
                    if path.exists():
                        self.read(path, target)
                        continue
                    if arm == "W" and np.array_equal(weights[1], weights[2]):
                        source = stage.case_path(path.parent, name, seed, "norm", "N")
                        with np.load(source) as same:
                            result = {k:same[k] for k in same.files if k not in ("row_index","release_id","sample_start0","label")}
                    else:
                        view, _ = self.wave_view(fit, "norm")
                        result = self.train_one(view, fit, dev, target, weights[i], seed)
                    mpd.record(path, result, target, self.ids, self.times, self.y)
                    print(name, seed, arm, round(float(result["fit_seconds"]),1), "s", flush=True)

    def report(self):
        obs = self.observations([("norm",a) for a in ARMS], ROOT, diagnostics=False)
        shared = {(r["release_id"], r["seed"]): r["threshold"] for r in obs if r["condition"] == "norm/U/oof"}
        extra = []
        for r in obs:
            sid, seed = r["release_id"], r["seed"]
            arm = r["condition"].split("/")[1]
            rows = np.flatnonzero(self.ids == sid)
            prob = expit(self.read(self.student_path(sid,seed,"norm",arm), rows).astype(np.float64))
            cutoff = shared[sid,seed]
            extra.append({**r, "condition": f"norm/{arm}/shared_U", "threshold": cutoff, "source_oof_ba": "",
                          **score_metrics(prob, self.y[rows], cutoff)})
        contrasts = {f"{a}-{b}/{rule}": [(f"norm/{a}/{rule}",1),(f"norm/{b}/{rule}",-1)]
                     for rule in ("oof","shared_U") for a,b in CONTRASTS}
        summarize(ROOT, obs+extra, self.unique_ids, mpd.SEEDS, contrasts, self.config)
        export_person_ba(self.unique_ids)


def export_person_ba(ids):
    """One row per person, with absolute BA and the four prespecified contrasts."""
    with (ROOT / "metrics_by_person.csv").open(encoding="utf-8", newline="") as stream:
        lookup = {(int(r["release_id"]), r["condition"]): 100*float(r["ba"]) for r in csv.DictReader(stream)}
    rows = []
    for sid in ids:
        ba = {arm: lookup[sid, f"norm/{arm}/oof"] for arm in ARMS}
        rows.append({"release_id": sid, **{f"{arm}_BA_pct": value for arm, value in ba.items()},
                     **{f"{a}-{b}_pp": ba[a]-ba[b] for a, b in CONTRASTS}})
    write_csv(ROOT / "person_ba.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["weights","train","report"])
    phase = parser.parse_args().phase
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    run = Experiment()
    if phase == "weights":
        run.calculate_weights()
    if phase == "train":
        run.run()
    if phase == "report":
        run.report()


if __name__ == "__main__":
    main()
