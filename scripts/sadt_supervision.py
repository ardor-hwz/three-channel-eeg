"""Compare matched three-electrode students across SADT participants."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import torch

from metrics import score_metrics, summarize, write_csv
from sadt_baseline import freeze, load_data, make_splits
from sadt_fits import (ARMS, SOFT_WEIGHT, TEMPERATURE, read_fit, run_fit, student_path,
                       teacher_path, teacher_splits, train_outer)
from spectral_teacher import batch_features, fit_features
from summary_targets import AUX_WEIGHT, aggregate, features, mapping, standardized


ROOT = Path(__file__).resolve().parents[1]


def spectral_targets(blocks, fold, y, ids, config):
    targets = {ch: np.full(len(y), np.nan) for ch in blocks}
    test = ids == fold["test_id"]
    auc = {ch: [] for ch in blocks}
    for part in fold["teacher_folds"]:
        fit, dev, probe = [np.isin(ids, part[k]) for k in ("train_ids", "dev_ids", "probe_ids")]
        evaluate = test | probe
        for ch, target in targets.items():
            p, _, _ = fit_features(blocks[ch]["spatial"], fit, dev, evaluate, y, ids, config)
            target[probe] = p[probe[evaluate]]
            auc[ch].append(roc_auc_score(y[test], p[test[evaluate]]))
    return targets, 100 * (np.mean(auc[30]) - np.mean(auc[3]))


def ranking_mask(rule, fold, fit, y, ids, rows, seeds):
    training_ids = ids[fit]
    mask = np.zeros((len(training_ids), len(training_ids)), dtype=bool)
    for part in fold["teacher_folds"]:
        probe = np.isin(ids, part["probe_ids"])
        scores = []
        for seed in seeds:
            identity = {"outer_id": fold["test_id"], "teacher_fold": part["fold"], "channels": 3, "seed": seed}
            path = teacher_path(ROOT / "results/sadt_cnn", fold["test_id"], seed, 3, part["fold"])
            prediction, _ = read_fit(path, identity, probe, y, ids, rows)
            scores.append(prediction["p_drowsy"])
        for sid in part["probe_ids"]:
            idx = np.flatnonzero(training_ids == sid)
            labels = y[fit][idx]
            pos, neg = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
            ranks = np.asarray([2 * rankdata(p[ids[probe] == sid]) for p in scores], dtype=np.int64)
            gap = np.abs(ranks[:, pos, None] - ranks[:, None, neg]).sum(axis=0).ravel()
            size = (len(gap) + 3) // 4
            if rule == "rank_low":
                first = np.minimum(pos[:, None], neg).ravel()
                second = np.maximum(pos[:, None], neg).ravel()
                chosen = np.lexsort((second, first, gap))[:size]
            else:
                rng = np.random.default_rng([20261126, fold["test_id"], sid])
                chosen = rng.choice(len(gap), size=size, replace=False)
            positive, negative = np.divmod(chosen, len(neg))
            mask[idx[pos[positive]], idx[neg[negative]]] = True
    return mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supervision", choices=["cnn", "spectral", "summary", "rank_low", "rank_random"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/sadt")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    config = json.loads((ROOT / "study/sadt.json").read_text())
    config["data_dir"] = str(args.data.resolve())
    device = torch.device(args.device or ("cpu" if args.supervision == "spectral" else "cuda"))
    torch.set_num_threads(2 if args.supervision == "spectral" else 4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    wave, y, ids, rows = load_data(config)
    indices = mapping(config["channel_order"], config["montages"]["3"]["indices"])
    three = np.ascontiguousarray(wave[:, indices["same"], :], dtype=np.float32)
    result = ROOT / "results" / ("sadt_" + args.supervision)
    (result / "students").mkdir(parents=True, exist_ok=True)
    freeze(result / "config.json", {"data": config, "device": str(device)})
    if args.supervision == "cnn":
        (result / "teachers").mkdir(exist_ok=True)
        inputs = {3: three, 30: np.ascontiguousarray(wave, dtype=np.float32)}
    elif args.supervision != "summary":
        blocks = batch_features(wave, config)
    else:
        summaries = {arm: aggregate(*features(np.ascontiguousarray(wave[:, indices[key], :],
                                          dtype=np.float32), config))
                     for arm, key in (("B", "same"), ("C", "extra"))}
    observations, teachers = [], []
    for fold in make_splits(config, ids, y):
        sid = fold["test_id"]
        fold["teacher_folds"] = teacher_splits(fold)
        fit, dev, test = np.isin(ids, fold["train_ids"]), np.isin(ids, fold["dev_ids"]), ids == sid
        if args.supervision == "cnn":
            train_outer(result, fold, inputs, y, ids, rows, config, device)
        elif args.supervision != "summary":
            targets, delta = spectral_targets(blocks, fold, y, ids, config)
            teachers.append({"release_id": sid, "difference_pp": delta})
            if args.supervision.startswith("rank"):
                mask = ranking_mask(args.supervision, fold, fit, y, ids, rows, config["cnn"]["seeds"])
        for seed in config["cnn"]["seeds"]:
            for arm, channels in ARMS.items():
                path = student_path(result, sid, seed, arm)
                identity = {"outer_id": sid, "seed": seed, "arm": arm}
                if args.supervision != "cnn":
                    soft = aux = ranking = None
                    if channels and args.supervision == "spectral":
                        soft = expit(logit(targets[channels][fit]) / TEMPERATURE).astype(np.float32), TEMPERATURE, SOFT_WEIGHT
                    if channels and args.supervision.startswith("rank"):
                        ranking = mask, logit(targets[channels][fit]).astype(np.float32), TEMPERATURE, SOFT_WEIGHT
                    if channels and args.supervision == "summary":
                        aux = standardized(summaries[arm], fit)[0], AUX_WEIGHT
                    run_fit(path, identity, fit, dev, test, three, y, ids, rows, seed,
                            config, device, distillation=soft, auxiliary=aux, ranking=ranking)
                scores, meta = read_fit(path, identity, test, y, ids, rows)
                observations.append({"condition": arm, "release_id": sid, "seed": seed,
                                     **score_metrics(scores["p_drowsy"], y[test], meta["threshold"])})
    contrasts = {f"{a}-{b}": [(a, 1), (b, -1)] for a, b in (("C", "B"), ("C", "A"), ("B", "A"))}
    summarize(result, observations, config["release_ids"], config["cnn"]["seeds"], contrasts, config)
    if teachers:
        write_csv(result / "teacher_by_person.csv", teachers)


if __name__ == "__main__":
    main()
