"""Fit three-channel MPD-DF students and select thresholds from source participants."""
import argparse
import torch

import mpd_distillation as mpd
from metrics import summarize
from mpd_students import Experiment, RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("supervision", choices=["summary", "distillation"])
    parser.add_argument("input", choices=["raw", "norm", "norm_rms"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    prefix = "summary" if args.supervision == "summary" else "scalar"
    arms = ["A", prefix + "_B", prefix + "_C"]
    cases = [(args.input, arm) for arm in arms]
    study = Experiment(RESULTS)
    for name, part in study.plan.items():
        study.run_context(name, part, cases)
    for fold in study.folds:
        study.run_context(f"test{fold['test_id']:02}", fold, cases, outer=True)
    out = RESULTS / f"{args.input}_{args.supervision}"
    out.mkdir(exist_ok=True)
    scores = study.observations(cases, out, diagnostics=False)
    names = [f"{args.input}/{arm}/oof" for arm in arms]
    contrasts = {key: [(names[i], 1), (names[j], -1)] for key, i, j in
                 (("B-A", 1, 0), ("C-A", 2, 0), ("C-B", 2, 1))}
    summarize(out, scores, study.unique_ids, mpd.SEEDS, contrasts, study.config)


if __name__ == "__main__":
    main()
