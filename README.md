# PPG-AFB

Companion code and aggregate results for *PPG-AFB: Resource-Efficient Atrial Fibrillation Burden Estimation from Intermittent Photoplethysmography Snapshots*.

## Manuscript tables

The seven numbered CSVs in [data](data/) follow the revised manuscript. They are transcriptions of reported values. Counts, confidence limits and adjusted p values have the precision displayed in the paper. The files are not independent re-estimates from raw observations.

| Table | Contents |
|---|---|
| [I](data/table_1_prv_features.csv) | Eleven PRV features and extraction parameters; bracketed citations use the manuscript numbering |
| [II](data/table_2_snapshot_methods.csv) | Pooled counts and metrics over 574 held-out segments, latency and six Holm comparisons with FCN |
| [III](data/table_3_quality_ablation.csv) | Ablation of the kurtosis score, skewness score and harmonic concentration |
| [IV](data/table_4_external_classification.csv) | Four train/test cohort combinations; the MIMIC-IV internal row repeats the FCN result in Table II |
| [V](data/table_5_full_sampling_models.csv) | Full-sampling regression models, eight comparisons with the eight-head encoder with positional encoding |
| [VI](data/table_6_sampling_ablation.csv) | Natural sampling, head-count comparison and matched-count single-factor ablations |
| [VII](data/table_7_matched_schedules.csv) | Personalized, uniform and random schedules at the same mean count; two comparisons with personalized sampling |

For Table II, the model names reflect the revised manuscript; the public files do not contain the original web inference logs. Local classifier inference and remote web response times use different measurement settings. Numerical agreement between tables does not establish identical run provenance. For Table V, the earlier repository release identified WAPE and CCC for several neural baselines as estimates from assumed moments. Row-level predictions verifying these entries are unavailable here. The without-PE baseline and parameter count come from the original comparison. The head-count comparison uses replay targets reconstructed from a seeded plotting script, as documented in the manuscript. For Table VI, single-factor WAPE is approximate. The reported eight-head main-analysis count is 24.85 ± 9.44; the corresponding head-count replay had 24.85 ± 2.82. Those masks and runs are not interchangeable.

## Reproduction materials

| Reviewer request | Public material and scope |
|---|---|
| Preprocessing and SQI | [MATLAB function](code/quality_window.m). Supply one finite, systolic-up, 30-s PPG vector at 200 Hz (6,000 samples). Outputs include filtered PPG, pulse peaks, cycle coverage, component scores, SQI and pass/fail. Requires Signal Processing and Statistics and Machine Learning toolboxes. The Pulsewatch calibration search and original clinical snapshot checkpoints are outside this release. The snapshot pipeline below starts from accepted pulse intervals. |
| Sampling algorithm and burden training | [Reference implementation](code/train_burden.py) and [settings](code/config.json). Six encoder layers, eight heads of dimension 16, total width 128, feed-forward width 512, fixed sinusoidal encoding and final-position readout. The first measurement is mandatory. Training uses continuous sampling weights; replay thresholds at 0.5 using only prior selected observations. This implementation follows the manuscript equations. A run linking these weights and masks to the main result has not been verified. |
| Random seeds | Test folds 1–5 use seeds 42–46; joint training uses the fold seed plus 1,000, shared by candidate settings. The paper reports seed 42 for fold assignment. The training script consumes the supplied assignment. |
| Folds, predictions and masks | [Archived burden inputs, held-out outputs and workbook masks](data/burden_replay/README.md) are available under release-specific IDs. Original clinical snapshot folds and participant-paired classification outputs are unavailable here. |
| Model checkpoints | The training script writes checkpoints for new runs. Five [full-sampling replay state dictionaries](models/full_sampling/) reproduce the Table V main point estimates on the reconstruction archive. The [provenance and replay guide](data/burden_replay/README.md) describes their origin. Personalized checkpoints are excluded. |
| Statistical scripts | [Paired metrics and tests](code/paired_statistics.py), [matched-schedule errors](code/schedule_errors.py), and [rhythm transition analysis](code/rhythm_summary.py). The first two are reference reanalysis tools; the Holm columns above remain author-reported. |

### Snapshot detection

Table IV uses 574 MIMIC-IV test segments (162 AF, 412 NSR) and 8,640 hourly wristband segments (1,251 AF, 7,389 NSR). On the wristband cohort, the MIMIC-IV-trained detector called 1,245 segments AF (1,165 true positives and 80 false positives). The wristband-trained detector called 1,285 segments AF (1,180 true positives and 105 false positives).

Run `python code/check_table_iv.py` to recalculate accuracy, sensitivity, and specificity from the published confusion counts for all four train/test combinations and cross-check the MIMIC-IV internal result against Table II.

The reference pipeline uses MATLAB for preprocessing and Python (NumPy 2+, SciPy, and PyTorch 2.6+ CPU) for feature extraction and training. For each 30-second 200-Hz recording, call `export_snapshot_ppi(raw)` in MATLAB with the code folder on the path. Append the recording metadata to the returned intervals. Combine accepted records into a CSV with the columns `id,segment,fold,label,interval_index,time_s,ppi_ms`. Specify fold numbers 1–5 at participant level and binary ECG labels (AF = 1). The interval index and elapsed time preserve gaps between valid runs.

```sh
python code/snapshot_features.py intervals.csv features.csv
python code/snapshot.py train features.csv snapshot_models held_out.csv
python code/snapshot.py replay-oof features.csv snapshot_models replayed.csv
python code/snapshot.py ensemble external_features.csv snapshot_models external_predictions.csv
```

The FCN has 11 inputs, ReLU layers of 64 and 32 units, and a sigmoid AF probability. Each round fits preprocessing on its three training folds, uses the next cyclic fold for validation and the designated fold for testing. The five-model ensemble averages probabilities for an external cohort. Short-series features that are undefined in the reference implementation are imputed with training-fold medians. Spectral features integrate the unnormalized, mean-centered Lomb–Scargle periodogram on a 0.001-Hz grid. These are explicit choices in this reference implementation. Published aggregate confusion counts do not contain the original segment-level predictions.

### Replay archived full sampling

See the [inputs, outputs, provenance and commands](data/burden_replay/README.md). For an importable version of the current manuscript policy and encoder, use [burden_architecture.py](code/burden_architecture.py).

### Run burden training

Use Python, NumPy and PyTorch (with batch-first Transformer layers and weights_only support). Set AF_INPUT_JSON to a local JSON file with aligned arrays: ids (unique participant IDs), x (72 binary snapshots per participant), y (reference burden, 0–1), hatch (integer 0–7), and fold (held-out fold 1–5). Use an empty AF_RERUN_OUTPUT directory for a new input or architecture. The next cyclic fold is the validation set; the other three are training folds. Run:

    python code/train_burden.py

The output directory contains local checkpoints, fold choices, participant predictions and hourly decision traces. The published aggregate CSVs are not inputs to this training command.

### Check the reported transition percentages

    python code/check_transitions.py
    python code/rhythm_summary.py hourly.csv transition_counts.csv

The first command needs only the released event counts. It reproduces the before/after sampling proportions in Figure 8(b) using hours −3 to −1 and +1 to +3, and the observed-state proportions by hour +3 in Figure 8(c). The second requires local rows id,hour,af,selected for every participant-hour. The source schedule for the figure was previously documented as incorporating six added AF-positive snapshots, six follow-up measurements and six compensating removals. Aggregate event counts alone cannot reconstruct that schedule or establish which time points the original fitted policy would have selected. With fixed risk and zero observed AF history, the threshold replay above resets the gap after each measurement and yields a fixed interval within that participant.

### Check held-out predictions

The following commands accept private input tables and print only summary statistics. Substitute actual prediction-column names for the examples.

    python code/paired_statistics.py burden burden.csv eight_head linear mlp
    python code/paired_statistics.py snapshot snapshot.csv fcn svm rf
    python code/schedule_errors.py schedules.csv

Burden CSV: one row per participant, with id, label (0–1), and one prediction column per model. The output includes MAE and RMSE with paired participant-bootstrap percentile intervals (10,000 resamples), WAPE, PCC, CCC, calibration of reference on prediction, mean bias and 95% limits of agreement (prediction minus reference). Snapshot CSV: id, segment, fold, label and binary predictions for the same segments from every model. For Table II, snapshot metrics pool all held-out segments and paired accuracy contrasts weight each segment equally while swapping at participant level. Use --average fold-macro for the equal-fold summary used in Table III. Both tasks use two-sided sign flips (50,000 draws, plus-one correction). Holm correction is applied once to all comparators passed in one invocation. To check a complete table, pass the entire family (six for Table II or eight for Table V).

Schedule CSV: id,strategy,repeat,count,label,prediction. Supply full, personalized and uniform once per participant (repeat=1), and random for repeats 1 through 100. Absolute and squared errors are averaged within each participant over repetitions before cohort summaries and the two paired tests. EGR uses full sampling as the reference. Statistical checks default to seed 42 and accept --seed. These commands require original paired inputs; the printed values in the manuscript cannot recover the underlying pairs.

External resources: [MIMIC-IV Waveform Database v0.1.0](https://physionet.org/content/mimic4wdb/0.1.0/) and [Pulsewatch](https://www.synapse.org/Synapse:syn23565056).
