# Do additional EEG channels during training improve three-channel drowsiness classification in unseen individuals?

**Xueping Li, Qiaoling Wang, Wenhao Zhao, Yuan Yang and Zhibo Pang**  
Correspondence · Xueping Li (<lixueping@xaut.edu.cn>)  
Software implementation and maintenance · Wenhao Zhao

At deployment, the classifier receives one three-second EEG segment from Oz, Cz and Pz. During training, recordings from additional electrodes can supply a teacher's classification targets, seven spectral summaries, or weights for the segments within a labelled window. The study compares each of these choices with supervision derived from the same three electrodes. Each comparison holds out a participant throughout model fitting and threshold selection.

## Outcomes and statistical analysis

Participant-level differences are expressed in percentage points. Each student estimate first averages paired seeds within a participant. Figure 2a compares SADT teachers and students by AUROC. Panels b and c compare MPD-DF students by balanced accuracy (BA). The two cohorts have different definitions of drowsiness and are analysed separately.

The analysis prints eight estimates and their 95% intervals. It uses 50,000 participant-level bootstrap samples. For the SADT student, each draw resamples the same participants across all four distillation configurations. The 95th percentile of the largest absolute deviation across the four means determines the simultaneous interval. The remaining seven comparisons use percentile intervals.

## Prepare the EEG cohorts

| Cohort | Recordings and labels | Preparation |
|---|---|---|
| SADT | The unbalanced release contains 2,952 segments from 11 participants. Labels derive from driving reaction time. | Download the unbalanced MATLAB file. The reader groups its segments by released participant ID and preserves the within-participant row order. [Dataset](https://doi.org/10.6084/m9.figshare.16586957.v1) · [Provider's channel order](https://github.com/cuijiancorbin/A-Compact-and-Interpretable-Convolutional-Neural-Network-for-Single-Channel-EEG/blob/main/LeaveOneOut_acc.py#L16-L28) |
| MPD-DF | Physician-annotated EEG from 37 participants with both eligible classes. Stage 0 is alert and stages 2–4 are drowsy. | Place the 50 released `MPDDF_raw_XX_EEG.edf` recordings and their matching `MPDDF_raw_XX_Annotation.txt` files in one directory. The reader aligns the stage annotations to the EDF start time and retains complete 30-second windows within one eligible stage. [Dataset and annotations](https://doi.org/10.6084/m9.figshare.28455737.v2) |

The original fits used Python 3.10 and PyTorch 2.7.1. For model fitting, install PyTorch 2.7.1 separately, choosing a CUDA build for MPD-DF neural training. Then install the remaining dependencies from `requirements.txt`. Replace the example paths below with the locations of the downloaded recordings.

```sh
python -m pip install -r requirements.txt
python scripts/prepare_data.py sadt /path/to/unbalanced.mat
python scripts/prepare_data.py mpd /path/to/edf_directory
```

SADT uses the released reference and 128 Hz sampling rate. The study arrays have 30 channels and 384 samples per segment. Electrode names follow the provider's published ordering. For MPD-DF, the reader applies each EDF channel's voltage calibration, divides each parent window into ten segments, and resamples each segment independently to 128 Hz. The resulting 67,820 segments retain the label of their parent window.

## Fit the SADT comparisons

The direct-supervision benchmark compares power-only logistic regression and a compact CNN at 1, 3, 5 and 30 electrodes. The example below fits the three-channel linear model. The remaining commands fit three-channel students. In distillation, B and C use three- and 30-channel teachers. In summary regression, B uses Oz/Cz/Pz targets and C uses P3/P4/O1/O2 targets. A uses the class label alone.

```sh
python scripts/sadt_baseline.py --families linear --channels 3
python scripts/sadt_supervision.py cnn
python scripts/sadt_supervision.py spectral
python scripts/sadt_supervision.py rank_low
python scripts/sadt_supervision.py rank_random
python scripts/sadt_supervision.py summary
```

Both ranking comparisons read the three-channel CNN's source out-of-fold scores from the `cnn` experiment. The low-rank-gap condition selects alert–drowsy pairs within the same participant. The random condition matches this pair count within each participant. Both use the spectral-spatial teacher for their targets. The pointwise spectral student ran on CPU in the study. CNN distillation, ranking and the auxiliary-summary comparison used CUDA. All four distillation conditions are needed to estimate the simultaneous interval in Figure 2a. The summary experiment contributes a separate comparison.

## Fit the MPD-DF comparisons

For pointwise distillation, fit the raw-waveform three- and 32-channel teachers first. The second command uses three-channel students with segment-normalized waveforms and a log-RMS input. For Figure 2b, fit direct and auxiliary-summary students on segment-normalized input alone.

```sh
python scripts/mpd_distillation.py
python scripts/mpd_supervision.py distillation norm_rms
python scripts/mpd_supervision.py summary norm
```

For Figure 2c, derive the parent-window weights, fit the students, and evaluate their held-out scores in sequence. U weights all ten segments equally. N and W give additional weight to the three segments most strongly supporting the parent label under the three- and 32-channel teachers, respectively. Ties at the boundary share the remaining weight. P permutes W within each window. Each of the four students is evaluated on individual three-second segments using a threshold selected from source out-of-fold scores.

```sh
python scripts/parent_weighting.py weights
python scripts/parent_weighting.py train
python scripts/parent_weighting.py report
```

## Compare newly fitted results

Each supervision experiment writes seed-specific scores, participant means and paired differences under `results/`. After fitting the four SADT distillation conditions, the normalized MPD-DF summary students and the four parent-weighted students, use the following command to construct Figure 2 from the new fits.

```sh
python scripts/figure2.py --fits results --output results/Figure2_refit.pdf
```

Refit estimates can vary with hardware and numerical libraries. This repository covers the deployment benchmark and the three training-time supervision pathways. Additional electrode-location, alternative-student and residual-mismatch analyses are described in Online Resource 1.

## License

Wenhao Zhao releases the software under the [MIT License](LICENSE). The original EEG recordings are available under the terms stated by their respective data providers.
