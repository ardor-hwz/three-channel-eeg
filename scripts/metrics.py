"""Participant-level classification metrics and paired bootstrap contrasts."""
import csv

import numpy as np
from sklearn.metrics import roc_auc_score


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


METRICS = ("ba", "auroc", "alert_recall", "drowsy_recall")


def score_metrics(probabilities, label, threshold):
    hard = probabilities >= threshold
    alert = float((~hard[label == 0]).mean())
    drowsy = float(hard[label == 1].mean())
    return {"ba": (alert + drowsy) / 2, "auroc": roc_auc_score(label, probabilities),
            "alert_recall": alert, "drowsy_recall": drowsy,
            "decision": "mixed" if hard.any() and not hard.all() else ("drowsy" if hard.all() else "alert")}


def resamples(n, config):
    options = config["bootstrap"]
    return np.random.default_rng(options["seed"]).integers(0, n, size=(options["replicates"], n))


def summarize(results, observations, ids, seeds, contrasts, config):
    by_id, macros, paired, estimates = [], [], [], []
    boots = resamples(len(ids), config)
    cases = list(dict.fromkeys(item["condition"] for item in observations))
    lookup = {(r["condition"], r["release_id"], r["seed"]): r for r in observations}
    if len(lookup) != len(observations) or len(lookup) != len(cases) * len(ids) * len(seeds):
        raise ValueError("Expected exactly one score per condition, person, and seed")
    matrices = {}
    for case in cases:
        selected = [[lookup[case, sid, seed] for seed in seeds] for sid in ids]
        values = np.asarray([[[row[metric] for metric in METRICS] for row in group] for group in selected]).mean(axis=1)
        matrices[case] = values
        by_id.extend({"condition": case, "release_id": sid, **dict(zip(METRICS, row))}
                     for sid, row in zip(ids, values))
        decisions = [row["decision"] for group in selected for row in group]
        macros.append({"condition": case, **dict(zip(METRICS, values.mean(axis=0))),
                       "alert_only": decisions.count("alert"), "drowsy_only": decisions.count("drowsy"),
                       "mixed": decisions.count("mixed")})
    for name, terms in contrasts.items():
        difference = 100 * sum(weight * matrices[case] for case, weight in terms)
        paired.extend({"contrast": name, "release_id": sid,
                       **{f"{metric}_pp": value for metric, value in zip(METRICS, row)}}
                      for sid, row in zip(ids, difference))
        limits = np.quantile(difference[boots].mean(axis=1), [0.025, 0.975], axis=0)
        for ix, metric in enumerate(METRICS):
            delta = difference[:, ix]
            estimates.append({"contrast": name, "metric": metric, "estimate_pp": delta.mean(),
                              "lo_pp": limits[0, ix], "hi_pp": limits[1, ix],
                              "positive": int((delta > 1e-9).sum()), "negative": int((delta < -1e-9).sum()),
                              "tie": int((np.abs(delta) <= 1e-9).sum())})
    write_csv(results / "metrics_by_seed_person.csv", observations)
    write_csv(results / "metrics_by_person.csv", by_id)
    write_csv(results / "macro_metrics.csv", macros)
    write_csv(results / "paired_by_person.csv", paired)
    write_csv(results / "paired_summary.csv", estimates)
