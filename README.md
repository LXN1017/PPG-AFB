# PPG-AFB

This release groups the available materials by task. Commands below run from the repository root. The CSV files use pseudonymous IDs. Loading the sequence columns as strings preserves leading zeros.

| Task | Inputs, reference labels and outputs | Implementation and weights |
| --- | --- | --- |
| [Wristband AF snapshot classification](snapshot/) | [Table IV, wristband to wristband](snapshot/table_iv_wristband.csv) gives aggregate counts. The segment-level input features, ECG labels and held-out predictions for this run are unavailable in the release. | PPG preprocessing and SQI (MATLAB), PRV feature extraction and FCN training/inference (Python). The original wristband checkpoints for this row are unavailable. |
| [Full-sampling AF burden](full_sampling/) | [Held-out rows](full_sampling/full_oof.csv): ID, fold, 72 binary hourly snapshots, reference burden and prediction on a 0–1 scale. | [Encoder and replay](full_sampling/replay_full.py) and [five refitted checkpoints](full_sampling/weights/). |
| [Personalized sampling](personalized_sampling/) | [Workbook export](personalized_sampling/workbook_personalized.csv): ID, fold, HATCH, reference burden, 72 hourly snapshots, 72 selection indicators, selected count and saved burden prediction. | [Model and policy](personalized_sampling/burden_architecture.py), [training](personalized_sampling/train_burden.py), [settings](personalized_sampling/config.json) and [workbook check](personalized_sampling/check_workbook.py). No personalized checkpoint is distributed. |

## AF snapshot

The published wristband-to-wristband row covers 8,640 segments (1,251 AF and 7,389 non-AF), with TP 1,180, FN 71, FP 105 and TN 7,284. Aggregate counts cannot identify which individual segments were correctly classified. The binary sequences in the burden files are separate archives and cannot substitute for paired segment-level ECG labels and wristband FCN predictions.

For an independently supplied labeled dataset, use MATLAB with Signal Processing Toolbox and Statistics and Machine Learning Toolbox to export accepted pulse intervals with `snapshot/export_snapshot_ppi.m`. The interval CSV requires `id,segment,fold,label,interval_index,time_s,ppi_ms`. Use participant-level fold IDs 1–5 and ECG labels AF = 1, non-AF = 0. The Python pipeline (NumPy 2+, SciPy and PyTorch 2.6+) extracts 11 PRV features and can train a new FCN:

    python snapshot/snapshot_features.py intervals.csv features.csv
    python snapshot/snapshot.py train features.csv new_checkpoints predictions.csv
    python snapshot/snapshot.py replay-oof features.csv new_checkpoints replayed.csv

## Full-sampling AF burden

    python full_sampling/replay_full.py full_sampling/full_oof.csv

**Reference labels.** The authors identify the `reference` column in both burden CSVs as the AF burden measured in the clinical cohort. An earlier archive note attributed the labels to reconstruction from a plotting script. The authors report that this attribution was recorded in error. The correction concerns the source description of the existing labels.

**Model replay.** The archive records adjustments to the hourly inputs. The released weights come from a subsequent five-fold refit with ordinary mean squared error. Replay uses each record's held-out fold and checks the prediction against the stored output within an absolute tolerance of 0.000002.

## Personalized sampling

    python personalized_sampling/check_workbook.py personalized_sampling/workbook_personalized.csv

The checker validates the masks and summarizes the saved predictions. The workbook contains 2,982 selected positions (mean 24.85, sample SD 9.44) and saved-prediction MAE of 0.04057. A separate archived policy produced a different mask (sample SD 2.82), and replaying the workbook mask through that archived estimator gave MAE about 0.0521. Thus the workbook supports recomputing summary statistics, not reproducing its saved predictions from a matched fitted policy. The reference labels are described in the full-sampling section above.

For new training runs, set `AF_INPUT_JSON` to a JSON file with aligned `ids`, `x` (72 binary snapshots per participant), `y` (reference burden), `hatch` and `fold` (1–5). Set `AF_RERUN_OUTPUT` to an empty output directory and run `python personalized_sampling/train_burden.py`.
