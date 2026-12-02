"""Run matched 3-channel SADT distillation with within-training-ID cross-fitting."""

import json
from time import perf_counter

import numpy as np

from sadt_baseline import fit_cnn, select_threshold


ARMS = {"A": None, "B": 3, "C": 30}
TEACHERS = (3, 30)
TEMPERATURE = 2.0
SOFT_WEIGHT = 0.5


def teacher_splits(outer):
    ids = sorted(outer["train_ids"])
    groups = [ids[i::4] for i in range(4)]
    result = []
    for i, probe in enumerate(groups):
        dev = [groups[(i + 1) % 4][i % 2]]
        train = sorted(set(ids) - set(probe) - set(dev))
        if len(train) != 5 or len(probe) != 2 or set(dev) & set(probe):
            raise ValueError(f"Invalid teacher split in outer fold {outer['test_id']}")
        result.append({"fold": i + 1, "train_ids": train, "dev_ids": dev, "probe_ids": probe})
    return result


def teacher_path(results, sid, seed, channels, fold):
    return results / "teachers" / f"id{sid:02d}_seed{seed}_ch{channels:02d}_fold{fold}.npz"


def student_path(results, sid, seed, arm):
    return results / "students" / f"id{sid:02d}_seed{seed}_{arm}.npz"


def run_fit(path, identity, train, dev, score, inputs, y, groups, rows, seed, config, device,
            distillation=None, export_temperature=None, ranking=None, auxiliary=None, *, source_standardize=True,
            student_model=None):
    if path.exists():
        return
    start = perf_counter()
    counts = np.bincount(y[train], minlength=2)
    weights = train.sum() / (2 * counts)
    dev_scores, p, meta = fit_cnn(
        inputs, y, groups, train, dev, score, weights, seed, config, device,
        distillation=distillation, export_temperature=export_temperature, ranking=ranking, auxiliary=auxiliary,
        source_standardize=source_standardize, student_model=student_model,
    )
    threshold, dev_ba, dev_auc = select_threshold(dev_scores, y[dev], groups[dev], config)
    soft = {"p_soft": meta.pop("soft_scores")} if export_temperature is not None else {}
    meta.update({
        **identity, "threshold": threshold, "dev_ba": dev_ba, "dev_auroc": dev_auc,
        "train_weights": weights.tolist(), "fit_seconds": perf_counter() - start,
    })
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream, p_drowsy=p, release_id=groups[score], npz_row0=rows[score], label=y[score],
            metadata=json.dumps(meta), **soft,
        )
    temporary.replace(path)


def read_fit(path, identity, select, y, groups, rows):
    with np.load(path, allow_pickle=False) as fit:
        meta = json.loads(fit["metadata"].item())
        for key, value in identity.items():
            if meta[key] != value:
                raise ValueError(f"Wrong {key} in {path}")
        for field, expected in (("release_id", groups), ("npz_row0", rows), ("label", y)):
            if not np.array_equal(fit[field], expected[select]):
                raise ValueError(f"Wrong {field} in {path}")
        scores = {field: fit[field] for field in ("p_drowsy", "p_soft") if field in fit}
    for values in scores.values():
        if values.shape != (int(select.sum()),) or not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)):
            raise ValueError(f"Invalid saved scores in {path}")
    return scores, meta


def train_outer(results, outer, waves, y, groups, rows, config, device):
    sid = outer["test_id"]
    student_train = np.isin(groups, outer["train_ids"])
    student_dev = np.isin(groups, outer["dev_ids"])
    student_test = groups == sid
    for seed in config["cnn"]["seeds"]:
        started = perf_counter()
        teachers = {channels: np.full(len(y), np.nan) for channels in TEACHERS}
        for fold in outer["teacher_folds"]:
            train, dev, probe = [np.isin(groups, fold[f"{part}_ids"]) for part in ("train", "dev", "probe")]
            for channels, targets in teachers.items():
                if np.any(np.isfinite(targets[probe])):
                    raise ValueError(f"Duplicate teacher scores in outer {sid}, seed {seed}, ch {channels}")
                path = teacher_path(results, sid, seed, channels, fold["fold"])
                identity = {"outer_id": sid, "teacher_fold": fold["fold"], "channels": channels, "seed": seed}
                run_fit(path, identity, train, dev, probe, waves[channels], y, groups, rows, seed,
                        config, device, export_temperature=TEMPERATURE)
                scores, _ = read_fit(path, identity, probe, y, groups, rows)
                targets[probe] = scores["p_soft"]
        for channels, targets in teachers.items():
            if not np.array_equal(np.isfinite(targets), student_train):
                raise ValueError(f"Teacher targets differ from outer training pool in outer {sid}, ch {channels}")

        for arm, channels in ARMS.items():
            path = student_path(results, sid, seed, arm)
            identity = {"outer_id": sid, "arm": arm, "seed": seed, "teacher_channels": channels}
            kd = None if channels is None else (teachers[channels][student_train], TEMPERATURE, SOFT_WEIGHT)
            run_fit(path, identity, student_train, student_dev, student_test, waves[3], y, groups, rows,
                    seed, config, device, distillation=kd)
        print(f"Saved outer {sid:02d}, seed {seed}, 8 teachers + 3 students, {perf_counter() - started:.1f}s",
              flush=True)
