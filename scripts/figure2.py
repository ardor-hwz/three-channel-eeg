"""Draw the study figures from the paired contrasts reported in the manuscript."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLUE, TEAL, GREY, INK = "#245581", "#08746e", "#526372", "#172e40"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "pdf.fonttype": 42, "axes.labelcolor": INK,
                     "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def effect_panel(fig, top, heading, context, rows, limits, ticks, highlight=None):
    """Lay out rows in inches at print size; only the central axis uses effect units."""
    height = fig.get_figheight()
    row_height = .36
    plot_height = len(rows) * row_height
    fig.text(.008, top / height, heading, size=10.7, weight="bold", va="top")
    fig.text(.008, (top - .21) / height, context, size=8.6, va="top", color=GREY)
    fig.text(.994, (top - .21) / height, "Estimate [95% CI]", ha="right",
             size=8.2, va="top", color=GREY)
    bottom = top - .41 - plot_height
    ax = fig.add_axes([.425, bottom / height, .284, plot_height / height])
    ax.set(xlim=limits, ylim=(len(rows) - .5, -.5), yticks=[], xticks=ticks)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GREY)
    ax.tick_params(axis="x", length=2.5, pad=2, labelsize=8.2, color=GREY)
    ax.axvline(0, color=GREY, lw=.8, ls=(0, (3, 2)))
    for i, (label, (mean, lo, hi)) in enumerate(rows):
        primary = i == highlight
        color = TEAL if primary else INK
        weight = "bold" if primary else "normal"
        y = (top - .41 - (i + .5) * row_height) / height
        fig.text(.008, y, label, va="center", fontsize=8.6, linespacing=1.05,
                 color=color, weight=weight)
        ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], color=color,
                    fmt="D" if primary else "o", ms=5 if primary else 4.2,
                    mfc=color if primary else "white", capsize=2.5, lw=1.35)
        value = f"{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]".replace("-", "−")
        fig.text(.994, y, value, ha="right", va="center", size=8.5, weight=weight,
                 color=color)
    return bottom - .34


def draw_pathways(teacher, student_ci, summary, windows, output):
    fig = plt.figure(figsize=(5.15, 5.15))
    top = effect_panel(fig, 5.09, "a   Classifier-output distillation",
                       "SADT   ·   AUROC difference (pp)", [
        ("Spectral-spatial teacher\n30 vs 3 channels", teacher),
        ("Three-channel student\n30- vs 3-channel teacher", student_ci)
    ], (-2, 7), [-2, 0, 2, 4, 6])
    top = effect_panel(fig, top, "b   Auxiliary-summary regression",
                       "MPD-DF, normalized input   ·   BA difference (pp)", [
        ("Same-channel summary vs\ndirect supervision (B−A)", summary["norm/B-A"]),
        ("Posterior summary vs\ndirect supervision (C−A)", summary["norm/C-A"]),
        ("Posterior vs same-channel\nsummary (C−B)", summary["norm/C-B"])
    ], (-1, 3), [-1, 0, 1, 2, 3], highlight=2)
    effect_panel(fig, top, "c   Teacher-guided segment weighting",
                 "MPD-DF   ·   BA difference (pp)", [
        ("32- vs 3-channel teacher\n(W−N, primary)", windows["W-N/oof"]),
        ("32-channel teacher vs\nuniform weights (W−U)", windows["W-U/oof"]),
         ("32-channel teacher vs\nderanged weights (W−P)", windows["W-P/oof"])
    ], (-3, 1), [-3, -2, -1, 0, 1], highlight=0)
    fig.savefig(output)
    plt.close(fig)


def fitted_contrasts(results):
    def read(path):
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    for row in read(results / "sadt_spectral/teacher_by_person.csv"):
        yield {**row, "contrast": "teacher"}
    for folder, label in (("cnn", "cnn_full"), ("spectral", "spectral_full"),
                          ("rank_low", "rank_low"), ("rank_random", "rank_random")):
        for row in read(results / f"sadt_{folder}/paired_by_person.csv"):
            if row["contrast"] == "C-B":
                yield {**row, "contrast": label, "difference_pp": row["auroc_pp"]}
    for row in read(results / "mpd_df_stage3/norm_summary/paired_by_person.csv"):
        yield {**row, "contrast": "norm/" + row["contrast"], "difference_pp": row["ba_pp"]}
    for row in read(results / "mpd_df_parent_weighted_training/paired_by_person.csv"):
        if row["contrast"] in {"W-N/oof", "W-U/oof", "W-P/oof"}:
            yield {**row, "difference_pp": row["ba_pp"]}


def estimates(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["contrast"], {})
        sid = int(row["release_id"])
        if sid in group:
            raise ValueError(f"Duplicate participant {sid} for {row['contrast']}")
        group[sid] = float(row["difference_pp"])
    intervals = {}
    boot_means = {}
    for name, group in groups.items():
        values = np.array([group[sid] for sid in sorted(group)])
        draws = np.random.default_rng(20261126).integers(len(values), size=(50000, len(values)))
        means = values[draws].mean(axis=1)
        intervals[name] = (values.mean(), *np.quantile(means, [0.025, 0.975]))
        boot_means[name] = means
    family = ["cnn_full", "spectral_full", "rank_low", "rank_random"]
    if any(groups[k].keys() != groups["teacher"].keys() for k in family):
        raise ValueError("All four SADT configurations must include the same participants.")
    deviations = np.stack([boot_means[k] - intervals[k][0] for k in family])
    half_width = np.quantile(np.max(np.abs(deviations), axis=0), 0.95)
    mean = intervals["spectral_full"][0]
    intervals["spectral_full"] = (mean, mean - half_width, mean + half_width)
    return intervals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Optional local CSV of paired participant contrasts.")
    source.add_argument("--fits", type=Path, default=ROOT / "results", help="Results directory for models fitted on the two cohorts.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/Figure2.pdf")
    args = parser.parse_args()
    if args.input:
        with args.input.open(encoding="utf-8", newline="") as stream:
            ci = estimates(csv.DictReader(stream))
    else:
        ci = estimates(fitted_contrasts(args.fits))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw_pathways(ci["teacher"], ci["spectral_full"], ci, ci, args.output)
    for name in ("teacher", "spectral_full", "norm/B-A", "norm/C-A", "norm/C-B", "W-N/oof", "W-U/oof", "W-P/oof"):
        mean, lo, hi = ci[name]
        print(f"{name:15} {mean:+.2f} [{lo:+.2f}, {hi:+.2f}] pp")
