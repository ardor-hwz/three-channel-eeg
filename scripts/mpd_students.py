"""Run MPD-DF threshold, segment-representation, and matched supervision experiments."""

from collections import defaultdict
from itertools import combinations_with_replacement
from time import perf_counter

import numpy as np
from scipy.special import expit
import torch
from torch import nn

import mpd_distillation as mpd
from sadt_baseline import CompactEEGNet, best_threshold, freeze, select_threshold, threshold_grid
from metrics import score_metrics, write_csv
from summary_targets import AUX_WEIGHT, aggregate, features, mapping, standardized


RESULTS = mpd.RESULTS.parent / "mpd_df_stage3"
N_GROUPS = 6
RMS_FLOOR_UV = 1e-6
LEGACY = {"A": "A", "scalar_B": "B", "scalar_C": "C"}


class AmplitudeStudent(CompactEEGNet):
    def __init__(self, seed, cnn):
        torch.manual_seed(seed)
        super().__init__(3, 384, cnn)
        self.amplitude = nn.Linear(3, 1, bias=False)
        nn.init.zeros_(self.amplitude.weight)
        torch.manual_seed(seed)

    def encode(self, wave):
        return super().encode(wave[..., :-1])

    def classify(self, embedding, wave):
        return super().classify(embedding, wave) + self.amplitude(wave[..., -1]).squeeze(1)


class SegmentData:
    def __init__(self, data):
        self.normalized, rms = normalize_segment(data.three)
        self.log_rms = rms.clamp_min(RMS_FLOOR_UV).log()
        self.device = data.device
        self.labels = data.labels

    def view(self, fit, form):
        if form == "norm":
            return SegmentView(self, None), np.empty((0, 3), dtype=np.float32)
        values = self.log_rms[torch.as_tensor(fit, device=self.device)]
        center = values.mean(dim=0)
        scale = values.std(dim=0, unbiased=False)
        scale = torch.where(scale == 0, 1, scale)
        return SegmentView(self, (center, scale)), torch.cat((center, scale), dim=1).T.cpu().numpy()


class SegmentView:
    def __init__(self, data, rms_stats):
        self.data = data
        self.device = data.device
        self.labels = data.labels
        self.rms_stats = rms_stats

    def batch(self, rows, channels, stats):
        indices = torch.as_tensor(rows, device=self.device)
        wave = self.data.normalized.index_select(0, indices)
        if self.rms_stats is None:
            return wave
        center, scale = self.rms_stats
        rms = (self.data.log_rms.index_select(0, indices) - center) / scale
        return torch.cat((wave, rms), dim=-1)


def normalize_segment(wave):
    centered = wave - wave.mean(dim=-1, keepdim=True)
    rms = centered.square().mean(dim=-1, keepdim=True).sqrt()
    return centered / torch.where(rms > RMS_FLOOR_UV, rms, 1.0), rms


def contexts(ids):
    groups = [ids[i::N_GROUPS] for i in range(N_GROUPS)]
    plan = {}
    for left, right in combinations_with_replacement(range(N_GROUPS), 2):
        probe = sorted(set(groups[left]) | set(groups[right]))
        remaining = sorted(set(ids) - set(probe))
        dev = sorted(remaining[(left + 2 * right + i * len(remaining) // 4) % len(remaining)]
                     for i in range(4))
        fit = sorted(set(remaining) - set(dev))
        if len(dev) != 4 or set(fit) | set(dev) | set(probe) != set(ids):
            raise ValueError("Invalid reserved calibration people")
        teachers = [{"inner": i, "probe_ids": fit[i::3], "fit_ids": sorted(set(fit) - set(fit[i::3]))}
                    for i in range(3)]
        plan[f"g{left}_g{right}"] = {"fit_ids": fit, "dev_ids": dev, "probe_ids": probe, "teachers": teachers}
    return groups, plan


def case_path(directory, name, seed, form, arm):
    return directory / f"{name}_{form}_seed{seed}_{arm}.npz"


class Experiment:
    def __init__(self, results):
        self.results = results
        for subdir in ("calibration", "students"):
            (results / subdir).mkdir(parents=True, exist_ok=True)
        self.rows, self.ids, self.times, self.parents, self.y, _, self.folds = mpd.manifest()
        self.config = mpd.protocol()
        self.unique_ids = self.config["release_ids"]
        self.groups, self.plan = contexts(self.unique_ids)
        self.summary_config = mpd.read_json(mpd.SETTINGS)
        order = mpd.read_json(mpd.ROOT / "study" / "mpd.json")["channel_order"]
        self.indices = mapping(order, mpd.LEADS)
        freeze(results / "splits.json", {"outer": self.folds, "group_ids": self.groups, "calibration": self.plan})
        self.waves = None
        self.segment = None
        self.summaries = None

    def data(self, form):
        if self.waves is None:
            self.waves = mpd.Waveforms(self.rows, self.ids, self.y)
        if form == "raw":
            return self.waves
        if self.segment is None:
            self.segment = SegmentData(self.waves)
        return self.segment

    def wave_view(self, fit, form):
        data = self.data(form)
        return (data, data.source_stats(fit, 3)) if form == "raw" else data.view(fit, form)

    def summary_targets(self):
        if self.summaries is None:
            data = self.data("raw")
            blocks = defaultdict(list)
            for start in range(0, len(self.y), 1024):
                for name, indices in self.indices.items():
                    waves = data.wide[start:start + 1024, indices, :]
                    blocks[name].append(aggregate(*features(waves, self.summary_config)))
            self.summaries = {key: np.concatenate(value) for key, value in blocks.items()}
            if not all(np.isfinite(value).all() for value in self.summaries.values()):
                raise ValueError("Nonfinite MPD-DF summary target")
        return self.summaries

    def auxiliary_targets(self, arm, fit):
        key = {"summary_B": "same", "summary_C": "extra"}[arm]
        return standardized(self.summary_targets()[key], fit)

    def student_model(self, form, arm, seed):
        return AmplitudeStudent(seed, self.config["cnn"]).cuda() if form == "norm_rms" else None

    def teacher_targets(self, name, context, fit, outer):
        soft = {ch: np.full(len(self.y), np.nan, dtype=np.float32) for ch in (3, 32)}
        data = self.data("raw")
        for part in context["teachers"]:
            if set(part["fit_ids"]) & set(part["probe_ids"]) or set(part["fit_ids"] + part["probe_ids"]) != set(context["fit_ids"]):
                raise ValueError(f"Teacher cross-fit uses people outside student fit pool: {name}")
            tfit = mpd.fold_rows(self.ids, part["fit_ids"])
            probe = mpd.fold_rows(self.ids, part["probe_ids"])
            for ch in soft:
                if outer:
                    path = mpd.teacher_file(context["test_id"], part["inner"], ch)
                else:
                    path = self.results / "teachers" / f"{name}_inner{part['inner']}_{ch}ch.npz"
                if not path.exists():
                    if outer:
                        raise FileNotFoundError(f"Run mpd_distillation.py to fit the raw-waveform teacher: {path}")
                    path.parent.mkdir(exist_ok=True)
                    result = mpd.train(data, self.y, self.ids, tfit, None, probe, ch, mpd.TEACHER_SEED,
                                       self.config, data.source_stats(tfit, ch))
                    mpd.record(path, result, probe, self.ids, self.times, self.y)
                logits = self.read(path, probe)
                if np.isfinite(soft[ch][probe]).any():
                    raise ValueError(f"Duplicate teacher predictions for {name}")
                soft[ch][probe] = expit(logits / mpd.TEMPERATURE)
        if any(not np.array_equal(np.flatnonzero(np.isfinite(values)), fit) for values in soft.values()):
            raise ValueError(f"Teacher predictions must cover precisely the student fit rows: {name}")
        return {"scalar_B": soft[3], "scalar_C": soft[32]}

    def read(self, path, rows):
        logits = mpd.load_scores(path, rows, self.ids, self.times, self.y)
        if logits.shape != rows.shape:
            raise ValueError(f"Wrong logits shape: {path}")
        return logits

    def run_context(self, name, part, cases, outer=False):
        start = perf_counter()
        fit = mpd.fold_rows(self.ids, part["fit_ids"])
        dev = mpd.fold_rows(self.ids, part["dev_ids"])
        target = mpd.fold_rows(self.ids, [part["test_id"]] if outer else part["probe_ids"])
        if np.intersect1d(fit, dev).size or np.intersect1d(np.union1d(fit, dev), target).size:
            raise ValueError(f"Overlapping fit/selection/scoring pools: {name}")
        jobs = []
        for form, arm in cases:
            for seed in mpd.SEEDS:
                path = (self.student_path(part["test_id"], seed, form, arm) if outer
                        else self.calibration_path(name, seed, form, arm))
                if path.exists():
                    self.read(path, target)
                elif outer and form == "raw" and arm in LEGACY:
                    raise FileNotFoundError(f"Run mpd_distillation.py to fit the raw-waveform student: {path}")
                else:
                    jobs.append((form, arm, seed, path))
        if not jobs:
            return
        soft = self.teacher_targets(name, part, fit, outer) if any(arm.startswith("scalar") for _, arm, _, _ in jobs) else {}
        views, aux = {}, {}
        for form, arm, seed, path in jobs:
            if form not in views:
                views[form] = self.wave_view(fit, form)
            if arm.startswith("summary") and arm not in aux:
                aux[arm] = self.auxiliary_targets(arm, fit)
            view, stats = views[form]
            targets, center, scale = aux.get(arm, (None, None, None))
            model = self.student_model(form, arm, seed)
            clock = perf_counter()
            result = mpd.train(view, self.y, self.ids, fit, dev, target, 3, seed, self.config, stats,
                               soft=soft.get(arm), auxiliary=(targets, AUX_WEIGHT) if targets is not None else None,
                               student_model=model)
            if targets is not None:
                result.update(summary_center=center, summary_scale=scale)
            mpd.record(path, {**result, "fit_seconds": perf_counter() - clock}, target, self.ids, self.times, self.y)
        print(f"MPD-DF | {name} | {len(jobs)} new students | {perf_counter()-start:.1f}s", flush=True)

    def student_path(self, sid, seed, form, arm):
        if form == "raw" and arm in LEGACY:
            return mpd.student_file(sid, seed, LEGACY[arm])
        return case_path(self.results / "students", f"test{sid:02}", seed, form, arm)

    def calibration_path(self, name, seed, form, arm):
        return case_path(self.results / "calibration", name, seed, form, arm)

    def observations(self, cases, store, *, diagnostics=True):
        cache = {}
        output = []
        grid = threshold_grid(self.config)
        for form, arm in cases:
            for seed in mpd.SEEDS:
                for name, part in self.plan.items():
                    rows = mpd.fold_rows(self.ids, part["probe_ids"])
                    path = self.calibration_path(name, seed, form, arm)
                    scores = expit(self.read(path, rows).astype(np.float64))
                    curves = {}
                    for sid in part["probe_ids"]:
                        person = self.ids[rows] == sid
                        alert = np.sort(scores[person & (self.y[rows] == 0)])
                        drowsy = np.sort(scores[person & (self.y[rows] == 1)])
                        curves[sid] = (np.searchsorted(alert, grid) / len(alert)
                                       + (len(drowsy) - np.searchsorted(drowsy, grid)) / len(drowsy)) / 2
                    cache[name] = curves
                for sid in self.unique_ids:
                    own = next(i for i, group in enumerate(self.groups) if sid in group)
                    source_curves = {}
                    for index, group in enumerate(self.groups):
                        name = f"g{min(own, index)}_g{max(own, index)}"
                        if sid in self.plan[name]["fit_ids"] + self.plan[name]["dev_ids"]:
                            raise ValueError(f"Outer test person in a calibration fit/selection pool: {sid}")
                        source_curves.update({person: cache[name][person] for person in group if person != sid})
                    source = sorted(source_curves)
                    if source != [person for person in self.unique_ids if person != sid]:
                        raise ValueError(f"Incomplete source calibration for {sid}")
                    threshold, source_ba = best_threshold(grid, np.mean([source_curves[person] for person in source], axis=0))
                    test = np.flatnonzero(self.ids == sid)
                    path = self.student_path(sid, seed, form, arm)
                    probability = expit(self.read(path, test).astype(np.float64))
                    thresholds = {"oof": threshold}
                    if diagnostics:
                        if form == "raw":
                            with np.load(path) as record:
                                thresholds["legacy"] = float(record["threshold"])
                        thresholds["oracle"] = select_threshold(probability, self.y[test], self.ids[test], self.config)[0]
                    for rule, cutoff in thresholds.items():
                        output.append({"condition": f"{form}/{arm}/{rule}", "release_id": sid, "seed": seed,
                                       "threshold": cutoff, "source_oof_ba": source_ba,
                                       "n_alert": int((self.y[test] == 0).sum()), "n_drowsy": int((self.y[test] == 1).sum()),
                                       **score_metrics(probability, self.y[test], cutoff)})
        write_csv(store / "thresholds_and_scores.csv", output)
        return output
