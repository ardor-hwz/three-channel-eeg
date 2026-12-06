# Participant-linked soft-target levels retain most of the multichannel-to-three-channel EEG distillation gain under segment normalization

**Xueping Li, Qiaoling Wang, Wenhao Zhao, Yuan Yang and Zhibo Pang**  
Correspondence · Xueping Li (<lixueping@xaut.edu.cn>)  
Software implementation and maintenance · Wenhao Zhao

## Overview

Wearable drowsiness monitors must classify short, low-density electroencephalography (EEG) segments from unseen individuals without test-time calibration, whereas laboratory datasets routinely record 30 or 32 scalp channels during model development. This repository accompanies our study of training-time multichannel-to-three-channel (`Oz`, `Cz`, `Pz`) supervision under strict leave-one-participant-out (LOPO) evaluation across two public driving-fatigue cohorts:

- **MPD-DF** ($n = 37$ dual-class participants, 6,782 physician-rated 30-s parent windows, 67,820 ordered 3-s segments; 3- and 32-channel teachers).
- **SADT** ($n = 11$ participants, 2,952 reaction-time-labeled 3-s epochs; 1-, 3-, 5-, and 30-channel benchmarks and 3/30-channel teachers).

Every deployed student model is fixed to a single 3-s `Oz/Cz/Pz` input segment (384 samples at 128 Hz) with source-only hyperparameter tuning and out-of-fold decision-threshold selection. Across matched three-channel supervision controls, the code implements pointwise classifier-output distillation, teacher-preprocessing comparisons, parameter-matched electrode replication, soft-target granularity attribution, multi-task spectral-summary regression, parent-window segment weighting, and paired bootstrap statistical inference.

## Paper-to-Code Mapping

| Manuscript scope | Primary scripts and configurations |
|---|---|
| Paired bootstrap intervals, TOST margins, and 7-test Holm family (Tables 2, 3, 5; Section S8) | [`scripts/recompute_tables.py`](scripts/recompute_tables.py), [`study/attribution.json`](study/attribution.json) |
| Cohort ingestion, voltage calibration, and LOPO manifests (Section 2.1; Section S1) | [`scripts/prepare_data.py`](scripts/prepare_data.py), [`study/mpd.json`](study/mpd.json), [`study/sadt.json`](study/sadt.json) |
| MPD-DF pointwise distillation, teacher normalization, replication, value–order swaps, and `H`/`P`/`PC`/`Person` targets (Sections 3.1–3.3; Tables 2–3) | [`scripts/mpd_attribution.py`](scripts/mpd_attribution.py), [`scripts/mpd_students.py`](scripts/mpd_students.py) |
| SADT nested montage baselines, four-configuration distillation, and auxiliary summaries (Section 3.4; Table 4; Section S3) | [`scripts/sadt_baseline.py`](scripts/sadt_baseline.py), [`scripts/sadt_supervision.py`](scripts/sadt_supervision.py), [`scripts/spectral_teacher.py`](scripts/spectral_teacher.py) |
| MPD-DF auxiliary spectral-summary regression, parent-window weighting, and multi-pathway plots (Section 3.4; Table 4; Section S3) | [`scripts/mpd_supervision.py`](scripts/mpd_supervision.py), [`scripts/mpd_distillation.py`](scripts/mpd_distillation.py), [`scripts/parent_weighting.py`](scripts/parent_weighting.py), [`scripts/figure2.py`](scripts/figure2.py) |

## Recomputing Statistical Summaries from Supplementary Data

To reproduce the point estimates, 95% confidence intervals, equivalence bounds, and Holm-adjusted *p*-values directly from the article's anonymized participant-level data archive (`supplementary_data.zip`), install NumPy and run:

```sh
python -m pip install numpy==1.26.4
python scripts/recompute_tables.py /path/to/supplementary_data.zip --output results/tables
```

The script applies 50,000 paired bootstrap replicates (participant resampling, plus crossed participant-by-seed and participant-by-allocation resampling where specified in [`study/attribution.json`](study/attribution.json)) and writes three summary tables:

| Output file | Contents |
|---|---|
| `effects.csv` | Participant-level and crossed bootstrap summaries (balanced accuracy [BA] and AUROC, in % and percentage points [pp]) for teacher preprocessing, five student seeds, 32-input replication, value–order swaps, window-mean and pooled targets (`H`, `P`, `PC`, `Person`, `Class`, `Global`), 30-s parent-window probability aggregation, unadapted MPD-DF-to-SADT transfer, and ten 50%-coverage allocations. |
| `holm_primary_ba.csv` | Two-sided zero-centered bootstrap *p*-values and Holm-adjusted *p*-values across the seven primary MPD-DF BA contrasts. |
| `window_mean_loss_margins.csv` | Two-sided 90% TOST interval and one-sided 95% upper bound for $C' - H$ BA against $\pm 0.5$ and $\pm 1.0$ pp margins. |

## End-to-End Training from Public EEG Datasets

### 1. Environment and Cohort Preparation

Model training was developed with Python 3.10 and PyTorch 2.7.1 (with CUDA enabled for MPD-DF neural experiments). Install PyTorch for your CUDA toolkit first, then install the remaining scientific Python packages:

```sh
python -m pip install -r requirements.txt
```

Download the two public EEG releases from their repositories and build the standardized local manifests:

| Cohort | Public data source | Local preparation |
|---|---|---|
| **SADT** | [Figshare segmented release](https://doi.org/10.6084/m9.figshare.16586957.v1) (`10.6084/m9.figshare.16586957.v1`) · [Channel order reference](https://github.com/cuijiancorbin/A-Compact-and-Interpretable-Convolutional-Neural-Network-for-Single-Channel-EEG/blob/main/LeaveOneOut_acc.py#L16-L28) | Download the unbalanced MATLAB file (2,952 3-s epochs × 30 channels × 384 samples at 128 Hz across 11 participants). |
| **MPD-DF** | [Figshare dataset and annotations](https://doi.org/10.6084/m9.figshare.28455737.v2) (`10.6084/m9.figshare.28455737.v2`) | Place the 50 `MPDDF_raw_XX_EEG.edf` files and matching `MPDDF_raw_XX_Annotation.txt` files in one directory. Stage 0 is coded as alert and stages 2–4 as drowsy (stage 1 excluded), yielding 37 dual-class participants and 67,820 3-s segments resampled to 128 Hz. |

```sh
python scripts/prepare_data.py sadt /path/to/unbalanced.mat
python scripts/prepare_data.py mpd /path/to/edf_directory
```

### 2. MPD-DF Pointwise Distillation and Information Attribution (Tables 2–3)

With MPD-DF prepared under `data/mpd/`, run the matched pointwise distillation and attribution experiments on a CUDA-enabled GPU across teacher seeds `17, 29, 43` and student seeds `17, 29, 43` (pass `--teacher-seed 17` to run a single teacher seed):

```sh
python scripts/mpd_attribution.py preprocessing
python scripts/mpd_attribution.py attribution
```

- `preprocessing` trains matched 3- and 32-channel `CompactEEGNet` teachers under fitting-set source scaling (`B_src`, `C_src`) and per-segment RMS normalization with channel-wise log-RMS readout (`B'`, `C'`), holding the three-channel student architecture, normalized input, and 21-pair source-OOF threshold protocol fixed (`preprocessing_effects.csv`).
- `attribution` reuses the normalized teachers and trains matched students under the 32-input nearest-neighbor replication teacher (`M`), crossed within-window value–order targets (`S(3,32)` and `S(32,3)`), single aligned and mismatched window-mean logit shifts (`H` and `P`), and leave-window-out within-participant pooled means (`PC` and `Person`), writing per-participant scores and paired contrasts under `results/mpd_attribution/`. Minor floating-point variations may occur across different GPU architectures and CUDA versions.

### 3. Multi-Montage Baselines and Alternative Supervision Pathways (Table 4)

#### SADT deployment benchmark, output distillation, and auxiliary summaries

Evaluate L2-penalized log band-power logistic regression and `CompactEEGNet` across nested 1-, 3-, 5-, and 30-channel montages, followed by matched three-channel students under CNN pointwise distillation, spectral-spatial distillation, pairwise RankNet distillation (low-rank-gap and budget-matched random pairs), and posterior (`P3/P4/O1/O2`) versus same-channel (`Oz/Cz/Pz`) summary regression:

```sh
python scripts/sadt_baseline.py --families linear --channels 3
python scripts/sadt_supervision.py cnn
python scripts/sadt_supervision.py spectral
python scripts/sadt_supervision.py rank_low
python scripts/sadt_supervision.py rank_random
python scripts/sadt_supervision.py summary
```

#### MPD-DF auxiliary summaries and parent-window segment weighting

Fit the baseline raw-waveform teacher distillation, multi-task spectral-summary regression on segment-normalized inputs, and parent-window logit pooling under uniform (`U`), 3-channel teacher (`N`), 32-channel teacher (`W`), and within-window deranged (`P`) segment weights:

```sh
python scripts/mpd_distillation.py
python scripts/mpd_supervision.py distillation norm_rms
python scripts/mpd_supervision.py summary norm
python scripts/parent_weighting.py weights
python scripts/parent_weighting.py train
python scripts/parent_weighting.py report
```

To render the multi-pathway forest plot from the completed SADT and MPD-DF supervision runs:

```sh
python scripts/figure2.py --fits results --output results/supervision_pathways.pdf
```

## License

This software is released under the [MIT License](LICENSE). Public EEG datasets remain subject to the terms and licenses specified by their respective authors and hosting repositories.
