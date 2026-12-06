"""Train MPD-DF pointwise distillation, teacher-preprocessing, and soft-target attribution models."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn

import mpd_distillation as mpd
from metrics import summarize
from mpd_students import Experiment, RMS_FLOOR_UV, SegmentData, SegmentView, normalize_segment
from recompute_tables import effect, grid_from_rows, write_table


PLAN = mpd.read_json(mpd.ROOT / "study" / "attribution.json")
BASE = ("scalar_B", "scalar_C")
ATTRIBUTION = (
    "scalar_M",
    "scalar_S3_32",
    "scalar_S32_3",
    "scalar_H",
    "scalar_P",
    "scalar_PC",
    "scalar_Person",
)


class AmplitudeTeacher(nn.Module):
    def __init__(self, channels, seed, cnn):
        super().__init__()
        self.backbone = mpd.network(channels, seed, cnn, True)
        self.amplitude = nn.Linear(channels, 1, bias=False, device="cuda")
        nn.init.zeros_(self.amplitude.weight)
        torch.manual_seed(seed)

    def forward(self, wave):
        return self.backbone(wave[..., :-1]) + self.amplitude(wave[..., -1]).squeeze(1)


class WideSegments(SegmentData):
    """Hold normalized 32-channel waveforms in host memory and transfer mini-batches to CUDA."""

    def __init__(self, data):
        self.device, self.labels = data.device, data.labels
        self.normalized = np.empty_like(data.wide)
        self.log_rms = torch.empty((len(data.wide), 32, 1), device=self.device)
        for start in range(0, len(data.wide), 1024):
            block = slice(start, start + 1024)
            normalized, rms = normalize_segment(torch.as_tensor(data.wide[block], device=self.device))
            self.normalized[block] = normalized.cpu().numpy()
            self.log_rms[block] = rms.clamp_min(RMS_FLOOR_UV).log()

    def view(self, fit, form):
        narrow_style, stats = super().view(fit, form)
        return WideView(self, narrow_style.rms_stats), stats


class WideView(SegmentView):
    def batch(self, rows, channels, stats):
        wave = torch.as_tensor(self.data.normalized[rows], device=self.device)
        center, scale = self.rms_stats
        rms = (self.data.log_rms[torch.as_tensor(rows, device=self.device)] - center) / scale
        return torch.cat((wave, rms), dim=-1)


class ReplicatedView(SegmentView):
    def __init__(self, narrow, mapping):
        super().__init__(narrow.data, narrow.rms_stats)
        self.mapping = torch.as_tensor(mapping, device=self.device)

    def batch(self, rows, channels, stats):
        return super().batch(rows, 3, stats).index_select(1, self.mapping)


def replication_indices():
    deployment = ("Oz", "Cz", "Pz")
    order = mpd.read_json(mpd.ROOT / "study" / "mpd.json")["channel_order"]
    lookup = {name: deployment.index(lead) for lead, names in PLAN["replication_groups"].items() for name in names}
    return [lookup[name] for name in order]


def assign_values(values, order):
    result = np.empty_like(values)
    positions = np.argsort(order, axis=1, kind="stable")
    np.put_along_axis(result, positions, np.sort(values, axis=1), axis=1)
    return result


def donor_indices(parent_keys, labels):
    donors = np.arange(len(labels))
    people = parent_keys[:, 0]
    for person, label in np.unique(np.column_stack((people, labels)), axis=0):
        members = np.flatnonzero((people == person) & (labels == label))
        members = members[np.argsort(parent_keys[members, 1], kind="stable")]
        seed = np.random.SeedSequence([PLAN["mismatched_window_seed"], int(person), int(label)])
        shuffled = np.random.Generator(np.random.PCG64(seed)).permutation(members)
        donors[shuffled] = np.roll(shuffled, 1)
    return donors


def shifted_probabilities(narrow, means):
    """Preserve within-window logit spacings and match the target probability mean at temperature 2."""
    logits = narrow.astype(np.float64) / mpd.TEMPERATURE
    shifted = expit(logits)
    finite = np.isfinite(means)
    shifted[finite] = means[finite, None]
    solve = (means > 0) & (means < 1)
    z = logits[solve]
    desired = means[solve]
    low, high = logit(desired) - z.max(axis=1), logit(desired) - z.min(axis=1)
    for _ in range(44):
        middle = (low + high) / 2
        below = expit(z + middle[:, None]).mean(axis=1) < desired
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    shifted[solve] = expit(z + ((low + high) / 2)[:, None])
    return shifted.astype(np.float32)


def attribution_targets(narrow, wide, keys, labels):
    means = expit(wide.astype(np.float64) / mpd.TEMPERATURE).mean(axis=1)
    pc = np.full(len(means), np.nan)
    person_only = np.full(len(means), np.nan)
    for person in np.unique(keys[:, 0]):
        selected = np.flatnonzero(keys[:, 0] == person)
        classes, q = labels[selected], means[selected]
        totals = np.bincount(classes, weights=q, minlength=2)
        counts = np.bincount(classes, minlength=2)
        remove = classes[:, None] == np.arange(2)
        remaining = counts - remove
        other = np.divide(
            totals - remove * q[:, None],
            remaining,
            out=np.full(remaining.shape, np.nan),
            where=remaining > 0,
        )
        pc[selected] = other[np.arange(len(selected)), classes]
        person_only[selected] = other.mean(axis=1)
    return {
        "scalar_S3_32": expit(assign_values(narrow, wide) / mpd.TEMPERATURE),
        "scalar_S32_3": expit(assign_values(wide, narrow) / mpd.TEMPERATURE),
        "scalar_H": shifted_probabilities(narrow, means),
        "scalar_P": shifted_probabilities(narrow, means[donor_indices(keys, labels)]),
        "scalar_PC": shifted_probabilities(narrow, pc),
        "scalar_Person": shifted_probabilities(narrow, person_only),
    }


class PointwiseAttribution(Experiment):
    def __init__(self, folder, branch, teacher_seed, attribution):
        super().__init__(folder)
        self.branch, self.teacher_seed = branch, teacher_seed
        self.attribution = attribution
        self.wide_segments = None
        self.copy_indices = replication_indices()
        runtime = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=str(torch.__version__))
        metadata = {
            **self.config,
            "runtime": runtime,
            "teacher_seed": teacher_seed,
            "teacher_preprocessing": branch,
            "student_input": "norm_rms",
            "replication_indices0": self.copy_indices,
            "mismatched_window_seed": PLAN["mismatched_window_seed"],
        }
        (folder / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def teacher_view(self, fit, channels, replicated):
        if self.branch == "source_scaled":
            raw = self.data("raw")
            return raw, raw.source_stats(fit, channels), None
        if replicated or channels == 3:
            view, stats = self.wave_view(fit, "norm_rms")
            if replicated:
                view, stats = ReplicatedView(view, self.copy_indices), stats[:, self.copy_indices]
        else:
            if self.wide_segments is None:
                self.wide_segments = WideSegments(self.data("raw"))
            view, stats = self.wide_segments.view(fit, "norm_rms")
        return view, stats, AmplitudeTeacher(channels, self.teacher_seed, self.config["cnn"])

    def teacher_targets(self, name, context, fit, outer):
        arms = {"scalar_B": (3, False), "scalar_C": (32, False)}
        if self.attribution:
            arms["scalar_M"] = (32, True)
        logits = {arm: np.full(len(self.y), np.nan, dtype=np.float32) for arm in arms}
        directory = self.results / "teachers"
        directory.mkdir(exist_ok=True)
        dev = mpd.fold_rows(self.ids, context["dev_ids"])
        held_out = mpd.fold_rows(self.ids, [context["test_id"]]) if outer else None
        for part in context["teachers"]:
            train = mpd.fold_rows(self.ids, part["fit_ids"])
            probe = mpd.fold_rows(self.ids, part["probe_ids"])
            rows = np.concatenate((probe, dev, held_out)) if outer else probe
            for arm, (channels, replicated) in arms.items():
                path = directory / f"{name}_inner{part['inner']}_{arm}.npz"
                if not path.exists():
                    view, stats, model = self.teacher_view(train, channels, replicated)
                    result = mpd.train(
                        view, self.y, self.ids, train, None, rows, channels,
                        self.teacher_seed, self.config, stats, student_model=model,
                    )
                    mpd.record(path, result, rows, self.ids, self.times, self.y)
                logits[arm][probe] = self.read(path, rows)[:len(probe)]
        soft = {arm: expit(value / mpd.TEMPERATURE) for arm, value in logits.items()}
        if self.attribution:
            windows = fit.reshape(-1, 10)
            keys = np.stack((self.ids[windows[:, 0]], self.parents[windows[:, 0]]), axis=-1)
            narrow, wide = (logits[arm][windows] for arm in BASE)
            targets = attribution_targets(narrow, wide, keys, self.y[windows[:, 0]])
            for arm, values in targets.items():
                soft[arm] = np.full(len(self.y), np.nan, dtype=np.float32)
                soft[arm][fit] = values.ravel()
        return soft


def run_branch(output, branch, seed, attribution):
    study = PointwiseAttribution(output / f"teacher_seed{seed}" / branch, branch, seed, attribution)
    arms = (*BASE, *ATTRIBUTION) if attribution else BASE
    cases = [("norm_rms", arm) for arm in arms]
    for fold in study.folds:
        study.run_context(f"test{fold['test_id']:02}", fold, cases, outer=True)
    for name, part in study.plan.items():
        study.run_context(name, part, cases)
    out = study.results / ("scores_attribution" if attribution else "scores_preprocessing")
    out.mkdir(exist_ok=True)
    scores = study.observations(cases, out, diagnostics=False)
    comparisons = [(arm, "scalar_B") for arm in arms[1:]]
    if attribution:
        comparisons.extend((
            ("scalar_C", "scalar_M"),
            ("scalar_C", "scalar_S32_3"),
            ("scalar_H", "scalar_P"),
            ("scalar_H", "scalar_PC"),
            ("scalar_PC", "scalar_Person"),
            ("scalar_C", "scalar_H"),
        ))
    contrasts = {
        f"{left[7:]}-{right[7:]}": [(f"norm_rms/{left}/oof", 1), (f"norm_rms/{right}/oof", -1)]
        for left, right in comparisons
    }
    summarize(out, scores, study.unique_ids, mpd.SEEDS, contrasts, study.config)
    return scores


def load_saved_preprocessing(output, seeds):
    rows = []
    for teacher_seed in seeds:
        for branch in ("source_scaled", "segment_norm_log_rms"):
            path = output / f"teacher_seed{teacher_seed}" / branch / "scores_preprocessing" / "thresholds_and_scores.csv"
            if not path.exists():
                return None
            with path.open(encoding="utf-8", newline="") as stream:
                rows.extend(dict(row, teacher_seed=teacher_seed, branch=branch) for row in csv.DictReader(stream))
    return rows


def summarize_preprocessing(output, rows, seeds, filename, scope):
    people = tuple(sorted({str(row["release_id"]) for row in rows}, key=int))
    levels = (people, tuple(map(str, seeds)), tuple(map(str, mpd.SEEDS)))
    results = []
    for metric in ("ba", "auroc"):
        widths = {}
        for branch in ("source_scaled", "segment_norm_log_rms"):
            arms = []
            for arm in BASE:
                selected = [row for row in rows if row["branch"] == branch and row["condition"] == f"norm_rms/{arm}/oof"]
                arms.append(grid_from_rows(selected, ("release_id", "teacher_seed", "seed"), levels, metric))
            widths[branch] = 100 * (arms[1] - arms[0])
            results.append(effect("pointwise_preprocessing", branch, metric, widths[branch], "pp", scope=scope))
        interaction = widths["segment_norm_log_rms"] - widths["source_scaled"]
        results.append(effect("pointwise_preprocessing", "preprocessing_x_width_interaction", metric, interaction, "pp", scope=scope))
    write_table(output / filename, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=("preprocessing", "attribution"))
    parser.add_argument("--teacher-seed", choices=PLAN["teacher_seeds"], type=int)
    parser.add_argument("--output", type=Path, default=mpd.RESULTS.parent / "mpd_attribution")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("MPD-DF neural training requires a CUDA-enabled PyTorch installation")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seeds = [args.teacher_seed] if args.teacher_seed is not None else PLAN["teacher_seeds"]
    scores = []
    for seed in seeds:
        if args.analysis == "preprocessing":
            for branch in ("source_scaled", "segment_norm_log_rms"):
                observations = run_branch(args.output, branch, seed, False)
                scores.extend(dict(row, teacher_seed=seed, branch=branch) for row in observations)
        else:
            run_branch(args.output, "segment_norm_log_rms", seed, True)
    if args.analysis == "preprocessing":
        if args.teacher_seed is not None:
            summarize_preprocessing(
                args.output, scores, seeds, f"preprocessing_effects_seed{args.teacher_seed}.csv", f"teacher_{args.teacher_seed}"
            )
            all_rows = load_saved_preprocessing(args.output, PLAN["teacher_seeds"])
            if all_rows is not None:
                summarize_preprocessing(args.output, all_rows, PLAN["teacher_seeds"], "preprocessing_effects.csv", "all")
        else:
            summarize_preprocessing(args.output, scores, seeds, "preprocessing_effects.csv", "all")


if __name__ == "__main__":
    main()
