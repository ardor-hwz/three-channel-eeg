"""Recompute paired bootstrap estimates, confidence intervals, and Holm-adjusted p-values from supplementary_data.zip."""

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


CONFIG = Path(__file__).resolve().parents[1] / "study" / "attribution.json"
PLAN = json.loads(CONFIG.read_text(encoding="utf-8"))
SEED = PLAN["bootstrap"]["seed"]
REPLICATES = PLAN["bootstrap"]["replicates"]
TEACHERS = tuple(map(str, PLAN["teacher_seeds"]))
ORIGINAL = tuple(map(str, PLAN["student_seeds"]))
ALL_STUDENTS = (*ORIGINAL, *map(str, PLAN["additional_student_seeds"]))
PREAVERAGED = ("mean_" + "_".join(ORIGINAL),)
WIDTH = "C_prime_minus_B_prime"
METRICS = ("ba", "auroc")
SEED_AXES = ("release_id", "teacher_seed", "student_seed")


def load_csv(archive, name):
    with TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def participant_ids(rows):
    return tuple(sorted({str(row["release_id"]) for row in rows}, key=int))


def allocation_ids(rows):
    def order_key(label):
        digits = label.lstrip("A")
        return (0, int(digits)) if digits.isdigit() else (1, label)

    return tuple(sorted({str(row["allocation_id"]) for row in rows}, key=order_key))


def grid_from_rows(rows, keys, levels, field):
    shape = tuple(len(axis) for axis in levels)
    index = [{str(value): pos for pos, value in enumerate(axis)} for axis in levels]
    result = np.full(shape, np.nan, dtype=np.float64)
    for row in rows:
        cell = tuple(axis[str(row[key])] for axis, key in zip(index, keys))
        result[cell] = float(row[field])
    if not np.isfinite(result).all():
        raise ValueError(f"Missing or non-finite entries for '{field}' (shape {shape})")
    return result


@lru_cache(maxsize=None)
def resamples(size, seed):
    return np.random.default_rng(seed).integers(size, size=(REPLICATES, size))


@lru_cache(maxsize=None)
def weights(size, seed):
    draws = resamples(size, seed)
    return np.column_stack([(draws == index).mean(axis=1) for index in range(size)])


def bootstrap(grid, crossed):
    if not crossed:
        people = grid.reshape(len(grid), -1).mean(axis=1)
        return people[resamples(len(people), SEED)].mean(axis=1)
    draws = [weights(size, SEED + axis) for axis, size in enumerate(grid.shape)]
    if grid.ndim == 2:
        return np.einsum("ij,ij->i", draws[0] @ grid, draws[1])
    by_person_draw = (draws[0] @ grid.reshape(len(grid), -1)).reshape(REPLICATES, *grid.shape[1:])
    return np.einsum("bij,bi,bj->b", by_person_draw, draws[1], draws[2])


def effect(analysis, comparison, metric, grid, unit, *, scope="all", crossed=False):
    samples = bootstrap(grid, crossed)
    estimate = float(grid.mean())
    low, high = np.quantile(samples, [0.025, 0.975])
    p_value = ""
    if unit == "pp":
        p_value = (1 + np.count_nonzero(np.abs(samples - estimate) >= abs(estimate))) / (1 + REPLICATES)
    return dict(
        analysis=analysis,
        scope=scope,
        comparison=comparison,
        metric=metric,
        unit=unit,
        n_participants=len(grid),
        n_input_cells=grid.size,
        resampling="crossed" if crossed else "participants",
        estimate=estimate,
        ci_low=float(low),
        ci_high=float(high),
        p_value=p_value,
    )


def long_effects(rows):
    seed_axes_by_analysis = {
        "pointwise_preprocessing": (TEACHERS, ORIGINAL),
        "five_student_seeds": (TEACHERS, ALL_STUDENTS),
        "electrode_replication": (TEACHERS, PREAVERAGED),
        "mpd_to_sadt_transfer": (PREAVERAGED, PREAVERAGED),
        "value_order_reassignment": (TEACHERS, PREAVERAGED),
        "window_mean_and_pooling": (TEACHERS, ORIGINAL),
    }
    grouped = defaultdict(list)
    by_analysis = defaultdict(list)
    for row in rows:
        analysis = row["analysis"]
        if analysis in seed_axes_by_analysis:
            grouped[analysis, row["condition_or_contrast"], row["metric"].lower(), row["unit"]].append(row)
            by_analysis[analysis].append(row)

    results, grids = [], {}
    for (analysis, term, metric, unit), block in grouped.items():
        teachers, students = seed_axes_by_analysis[analysis]
        levels = (participant_ids(by_analysis[analysis]), teachers, students)
        grid = grid_from_rows(block, SEED_AXES, levels, "value")
        grids[analysis, term, metric] = grid
        results.append(effect(analysis, term, metric, grid, unit))
        if analysis == "five_student_seeds":
            results.append(effect(analysis, term, metric, grid, unit, crossed=True))
            for scope, selected in (("original_three", slice(0, 3)), ("additional_two", slice(3, 5))):
                for crossed in (False, True):
                    results.append(effect(analysis, term, metric, grid[:, :, selected], unit,
                                          scope=scope, crossed=crossed))
    return results, grids


def window_effects(rows):
    people = participant_ids(rows)
    levels = (people, TEACHERS, ALL_STUDENTS)
    alert = grid_from_rows(rows, SEED_AXES, levels, "n_alert_windows")[:, 0, 0]
    drowsy = grid_from_rows(rows, SEED_AXES, levels, "n_drowsy_windows")[:, 0, 0]
    subset = (alert >= 5) & (drowsy >= 5)

    def read(name, original=False):
        if original:
            selected = [row for row in rows if str(row["student_seed"]) in ORIGINAL]
            return grid_from_rows(selected, SEED_AXES, (people, TEACHERS, ORIGINAL), name)
        return grid_from_rows(rows, SEED_AXES, levels, name)

    results = []
    for metric in (*METRICS, "drowsy_recall", "alert_recall"):
        narrow, wide = (read(f"30s_{metric}_{arm}_pct") for arm in ("B_prime", "C_prime"))
        delta = wide - narrow
        for term, grid, unit in (("B_prime", narrow, "pct"), ("C_prime", wide, "pct"), (WIDTH, delta, "pp")):
            original = grid[:, :, :len(ORIGINAL)]
            results.append(effect("parent_window", term, metric, original, unit))
            results.append(effect("parent_window", term, metric, original[subset], unit, scope="both_classes_at_least_5"))
            for crossed in (False, True):
                results.append(effect("parent_window", term, metric, grid, unit, scope="all_five", crossed=crossed))
        if metric not in METRICS:
            continue
        for idx, seed in enumerate(TEACHERS):
            results.append(effect("parent_window", WIDTH, metric, delta[:, idx, :len(ORIGINAL)], "pp", scope=f"teacher_{seed}"))
        narrow_src, wide_src = (read(f"30s_{metric}_{arm}_pct", original=True) for arm in ("B_src", "C_src"))
        source = wide_src - narrow_src
        interaction = delta[:, :, :len(ORIGINAL)] - source
        for term, grid, unit in (
            ("B_src", narrow_src, "pct"),
            ("C_src", wide_src, "pct"),
            ("C_src_minus_B_src", source, "pp"),
            ("preprocessing_x_width_interaction", interaction, "pp"),
        ):
            results.append(effect("parent_window", term, metric, grid, unit))
        narrow_shift = narrow - read(f"3s_{metric}_B_prime_pct")
        wide_shift = wide - read(f"3s_{metric}_C_prime_pct")
        shift = wide_shift - narrow_shift
        for term, grid in (("B_prime", narrow_shift), ("C_prime", wide_shift), (WIDTH, shift)):
            results.append(effect("parent_window_minus_segment", term, metric, grid[:, :, :len(ORIGINAL)], "pp"))
            for crossed in (False, True):
                results.append(effect("parent_window_minus_segment", term, metric, grid, "pp", scope="all_five", crossed=crossed))
    return results


def coverage_effects(rows):
    keys = ("release_id", "allocation_id")
    levels = (participant_ids(rows), allocation_ids(rows))
    results = []
    for metric in METRICS:
        arms = {arm: grid_from_rows(rows, keys, levels, f"{metric}_{arm}_pct")
                for arm in ("N50", "W50", "T50", "T50_mis")}
        terms = [(arm, grid, "pct") for arm, grid in arms.items()]
        for left, right in (("W50", "N50"), ("T50", "W50"), ("T50", "T50_mis")):
            terms.append((f"{left}_minus_{right}", arms[left] - arms[right], "pp"))
        for term, grid, unit in terms:
            for crossed in (False, True):
                results.append(effect("half_coverage", term, metric, grid, unit, crossed=crossed))
    return results


def holm(results):
    effects = {
        (row["analysis"], row["comparison"], row["resampling"]): row
        for row in results if row["scope"] == "all" and row["metric"] == "ba"
    }
    family = [dict(effects[tuple(term)]) for term in PLAN["holm_ba_family"]]
    adjusted = 0.0
    for remaining, row in zip(range(len(family), 0, -1), sorted(family, key=lambda item: item["p_value"])):
        adjusted = min(1.0, max(adjusted, row["p_value"] * remaining))
        row["p_holm"] = adjusted
    return family


def margin_results(grid):
    low, high = np.quantile(bootstrap(grid, False), [0.05, 0.95])
    return [
        dict(
            margin_pp=margin,
            lower_90_pp=low,
            upper_90_pp=high,
            upper_one_sided_95_pp=high,
            noninferior=high < margin,
            equivalent=low > -margin and high < margin,
        )
        for margin in PLAN["equivalence_margins_pp"]
    ]


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to supplementary_data.zip")
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        results, grids = long_effects(
            load_csv(archive, "participant_metrics.csv") + load_csv(archive, "target_attribution.csv")
        )
        results.extend(window_effects(load_csv(archive, "window_aggregation.csv")))
        results.extend(coverage_effects(load_csv(archive, "allocation_results.csv")))
    adjusted = holm(results)
    margins = margin_results(grids["window_mean_and_pooling", "C_prime_minus_H", "ba"])
    args.output.mkdir(parents=True, exist_ok=True)
    write_table(args.output / "effects.csv", results)
    write_table(args.output / "holm_primary_ba.csv", adjusted)
    write_table(args.output / "window_mean_loss_margins.csv", margins)
    print(f"Wrote {len(results)} summary rows and 7 Holm-adjusted BA tests to {args.output}")


if __name__ == "__main__":
    main()
