"""Prepare three-second segments from the two public driving EEG cohorts."""
import argparse
import csv
import json
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[1]


def prepare_sadt(matfile, output):
    names = ("EEGsample", "substate", "subindex")
    try:
        arrays = loadmat(matfile, variable_names=names)
    except NotImplementedError:  # MATLAB v7.3 stores dimensions in reverse HDF5 order.
        import h5py
        with h5py.File(matfile) as file:
            arrays = {name: file[name][()].T for name in names}
    waves = arrays["EEGsample"]
    labels = arrays["substate"].ravel()
    ids = arrays["subindex"].ravel()
    if (waves.shape != (2952, 30, 384) or labels.shape != ids.shape or ids.size != len(waves)
            or not np.array_equal(np.unique(ids), np.arange(1, 12))
            or not np.array_equal(np.unique(labels, return_counts=True)[1], [1731, 1221])
            or not np.array_equal(np.unique(labels), [0, 1])):
        raise ValueError("Expected the unbalanced 11-participant release with 30 channels and 384 samples.")
    output.mkdir(parents=True, exist_ok=True)
    for sid in np.unique(ids):
        keep = ids == sid
        np.savez(output / f"{int(sid)}.npz", data=waves[keep], labels=labels[keep])


def edf_signal(path, channel_order):
    with path.open("rb") as stream:
        header = stream.read(256)
        n = int(header[252:256])
        offset = int(header[184:192])
        records = int(header[236:244])
        seconds = float(header[244:252])

        def fields(width):
            return [stream.read(width).strip() for _ in range(n)]

        electrodes = [s.decode("ascii") for s in fields(16)]
        fields(80)
        units = fields(8)
        physical_min, physical_max, digital_min, digital_max = [
            np.asarray(fields(8), dtype=float) for _ in range(4)
        ]
        fields(80)
        samples = np.asarray(fields(8), dtype=int)
    if (electrodes != channel_order or not np.all(samples == 500 * seconds)
            or not all(u in {b"uV", b"\xb5V", b"\xa6\xccV", "μV".encode(), "µV".encode()} for u in units)
            or np.any(digital_max <= digital_min) or np.any(physical_max <= physical_min)):
        raise ValueError(f"Unexpected montage, sampling rate or voltage calibration in {path.name}")
    gain = (physical_max - physical_min) / (digital_max - digital_min)
    baseline = physical_min - digital_min * gain
    signal = np.memmap(path, mode="r", dtype="<i2", offset=offset, shape=(records, n, int(samples[0])))
    return signal, gain, baseline


def participant_segments(path, windows, channel_order, destination):
    signal, gain, baseline = edf_signal(path, channel_order)
    width = signal.shape[-1]
    pending = destination.with_suffix(".part.npy")
    wave = np.lib.format.open_memmap(pending, "w+", dtype=np.float32,
                                     shape=(10 * len(windows), len(channel_order), 384))
    try:
        for i, (start, _, _) in enumerate(windows):
            stop = start + 15000
            if start < 0 or stop > len(signal) * width:
                raise ValueError(f"Window outside {path.name} at sample {start}")
            block = signal[start // width:(stop + width - 1) // width]
            samples = block.transpose(1, 0, 2).reshape(len(channel_order), -1)
            segments = samples[:, start % width:start % width + 15000].reshape(len(channel_order), 10, 1500)
            physical = segments.transpose(1, 0, 2) * gain[None, :, None] + baseline[None, :, None]
            wave[10*i:10*(i+1)] = resample_poly(physical, 32, 125, axis=-1, padtype="line")
    finally:
        del wave
    pending.replace(destination)


def clock_seconds(clock):
    hours, minutes, seconds = map(int, clock.split(":"))
    return 3600 * hours + 60 * minutes + seconds


def labelled_windows(annotation_file, start_clock, duration):
    marks = defaultdict(set)
    with annotation_file.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if not any(field.strip() for field in row):
                continue
            clock, _, label = (field.strip() for field in row)
            offset = clock_seconds(clock) - start_clock
            if offset < -43200:
                offset += 86400
            elif offset > 43200:
                offset -= 86400
            marks[offset].add(int(label) if label in {"0", "1", "2", "3", "4"} else -1)
    if not marks:
        raise ValueError(f"Empty annotation file: {annotation_file.name}")
    times, stages = [], []
    for time, labels in sorted(marks.items()):
        stage = next(iter(labels)) if len(labels) == 1 else -1
        if not stages or stage != stages[-1]:
            times.append(time)
            stages.append(stage)
    anchor = times[0]
    first = anchor + 30 * max(0, (-anchor + 29) // 30)
    windows = []
    for start in range(first, int(duration) - 29, 30):
        i = bisect_right(times, start) - 1
        if i + 1 < len(times) and times[i + 1] < start + 30:
            continue
        stage = stages[i]
        if stage in (0, 2, 3, 4):
            windows.append((500 * start, stage, int(stage > 0)))
    return windows


def prepare_mpd(folder, output):
    settings = json.loads((ROOT / "study/mpd.json").read_text())
    windows = {}
    for sid in range(1, 51):
        with (folder / f"MPDDF_raw_{sid:02}_EEG.edf").open("rb") as stream:
            header = stream.read(256)
        start = clock_seconds(header[176:184].decode("ascii").strip().replace(".", ":"))
        duration = int(header[236:244]) * float(header[244:252])
        selected = labelled_windows(folder / f"MPDDF_raw_{sid:02}_Annotation.txt", start, duration)
        if {label for _, _, label in selected} == {0, 1}:
            windows[sid] = selected
    (output / "waveforms").mkdir(parents=True, exist_ok=True)
    rows, splits = [], []
    for sid, selected in sorted(windows.items()):
        path = folder / f"MPDDF_raw_{sid:02}_EEG.edf"
        relative = f"waveforms/ID-{sid:02}.npy"
        participant_segments(path, selected, settings["channel_order"], output / relative)
        for i, (parent, stage, label) in enumerate(selected):
            for child in range(10):
                rows.append((sid, relative, 10*i + child, parent + 1500*child, parent, stage, label))
        count = sum(label for _, _, label in selected)
        splits.append({"test_release_id": sid, "source_release_ids": sorted(windows.keys() - {sid}),
                       "test_alert": 10 * (len(selected) - count), "test_drowsy": 10 * count})
    with (output / "evaluation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["release_id", "waveform", "row0", "sample_start0", "parent_sample_start0", "stage", "label"])
        writer.writerows(rows)
    (output / "loso.json").write_text(json.dumps({"rows": "evaluation.csv",
        "student_indices0": settings["student_indices0"], "splits": splits}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["sadt", "mpd"])
    parser.add_argument("source", type=Path, help="Unbalanced SADT MAT file or directory of MPD-DF EDF recordings and annotation files.")
    args = parser.parse_args()
    prepare = prepare_sadt if args.cohort == "sadt" else prepare_mpd
    prepare(args.source, ROOT / "data" / args.cohort)
