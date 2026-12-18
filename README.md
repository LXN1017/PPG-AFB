# PPG-AFB

This release groups the available materials by task. Commands below run from the repository root. The CSV files use pseudonymous IDs. Loading the sequence columns as strings preserves leading zeros.

| Task | Inputs, reference labels and outputs | Implementation and weights |
| --- | --- | --- |
| [Wristband AF snapshot classification](snapshot/) | [Table IV, wristband to wristband](snapshot/table_iv_wristband.csv) gives aggregate counts. The segment-level input features, ECG labels and held-out predictions for this run are unavailable in the release. | PPG preprocessing and SQI (MATLAB), PRV feature extraction and FCN training/inference (Python). The original wristband checkpoints for this row are unavailable. |
| [Full-sampling AF burden](full_sampling/) | [Held-out rows](full_sampling/full_oof.csv): ID, fold, 72 binary hourly snapshots, reference burden and prediction on a 0–1 scale. | [Encoder and replay](full_sampling/replay_full.py) and [five fold-specific checkpoints](full_sampling/weights/). |
| [Personalized sampling](personalized_sampling/) | [Workbook export](personalized_sampling/workbook_personalized.csv): ID, fold, HATCH, reference burden, 72 hourly snapshots, 72 selection indicators, selected count and saved burden prediction. | [Model and policy](personalized_sampling/burden_architecture.py), [training](personalized_sampling/train_burden.py), [settings](personalized_sampling/config.json) and [workbook check](personalized_sampling/check_workbook.py). No personalized checkpoint is distributed. |

In both burden files, `reference` is AF burden expressed as a fraction from 0 to 1.

## AF snapshot

The published wristband-to-wristband row covers 8,640 segments (1,251 AF and 7,389 non-AF), with TP 1,180, FN 71, FP 105 and TN 7,284. Aggregate counts cannot identify which individual segments were correctly classified. The binary sequences in the burden files are separate archives and cannot substitute for paired segment-level ECG labels and wristband FCN predictions.

For an independently supplied labeled dataset, use MATLAB with Signal Processing Toolbox and Statistics and Machine Learning Toolbox to export accepted pulse intervals with `snapshot/export_snapshot_ppi.m`. The interval CSV requires `id,segment,fold,label,interval_index,time_s,ppi_ms`. Use participant-level fold IDs 1–5 and ECG labels AF = 1, non-AF = 0. The Python pipeline (NumPy 2+, SciPy and PyTorch 2.6+) extracts 11 PRV features and can train a new FCN:

    python snapshot/snapshot_features.py intervals.csv features.csv
    python snapshot/snapshot.py train features.csv new_checkpoints predictions.csv
    python snapshot/snapshot.py replay-oof features.csv new_checkpoints replayed.csv

## Full-sampling AF burden

    python full_sampling/replay_full.py full_sampling/full_oof.csv

**Full-sampling results.** The five [fold-specific checkpoints](full_sampling/weights/) reproduce the saved out-of-fold predictions for all 120 participants. Using the 72 hourly snapshots per participant in [full_oof.csv](full_sampling/full_oof.csv), we obtained an MAE of 0.0348, an RMSE of 0.0464 and a Pearson correlation of 0.878. The script loads the checkpoint for each participant's held-out fold and checks every prediction against the saved value with an absolute tolerance of 0.000002.

**Training context.** The [training script](personalized_sampling/train_burden.py) implements the burden-stratified MSE described in the manuscript. The [archived release notes](https://github.com/LXN1017/PPG-AFB/blob/c07fe14b24abd2ce2c350f92e8590a44d563ad42/README.md#L27) document adjustments to the hourly inputs and describe ordinary MSE for the archived fit. The replay command verifies the stored predictions independently of the training procedure.

## Personalized sampling

    python personalized_sampling/check_workbook.py personalized_sampling/workbook_personalized.csv

The checker validates the masks and summarizes the saved predictions. The workbook contains 2,982 selected positions (mean 24.85, sample SD 9.44) and saved-prediction MAE of 0.04057. A separate archived policy produced a different mask (sample SD 2.82), and replaying the workbook mask through that archived estimator gave MAE about 0.0521. Thus the workbook supports recomputing summary statistics, not reproducing its saved predictions from a matched fitted policy.

For new training runs, set `AF_INPUT_JSON` to a JSON file with aligned `ids`, `x` (72 binary snapshots per participant), `y` (reference burden), `hatch` and `fold` (1–5). Set `AF_RERUN_OUTPUT` to an empty output directory and run `python personalized_sampling/train_burden.py`.
