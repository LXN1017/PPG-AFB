# PPG-AFB

Code for AF snapshot classification, AF burden estimation and personalized PPG sampling. The table distinguishes saved study outputs from software examples and later training runs.

| Task | Available material | Scope |
| --- | --- | --- |
| AF snapshot classification | [Preprocessing, SQI, PRV features and FCN](snapshot/), [aggregate wristband counts](snapshot/table_iv_wristband.csv) | The original classification folds and FCN checkpoints for the MIMIC-IV and wristband experiments are unavailable here. The [synthetic example](snapshot/example/) has its own [folds](snapshot/example/folds.csv) and [five FCNs](snapshot/example/weights/). |
| Full-sampling AF burden | [Participant folds and predictions](full_sampling/full_oof.csv), [five checkpoints](full_sampling/weights/), [replay](full_sampling/replay_full.py) | The checkpoints reproduce all 120 saved predictions with the adjusted hourly inputs used for that replay. |
| Personalized sampling | [Participant folds, masks and predictions](personalized_sampling/workbook_personalized.csv), [policy](personalized_sampling/burden_architecture.py), [training](personalized_sampling/train_burden.py), [configuration](personalized_sampling/config.json) | The [five later refits](personalized_sampling/refit/) do not reproduce the saved masks or predictions. The original matching joint checkpoints have not been located. |
| Statistical analysis | [Paired tests, intervals, agreement, calibration and sampling efficiency](analysis/) | This implementation follows the manuscript methods. Running the original comparisons requires the corresponding held-out predictions and reference labels. |

## Public files and local inputs

The two burden CSVs use the same pseudonyms and five held-out folds. Predictions are fractions in [0, 1]. Read `selected_72` as a string. Each bit indicates whether a measurement was selected at that hour. It does not encode the rhythm. The current files omit individual HATCH scores, reference burdens and hourly rhythm observations. Earlier commits are unchanged. Keep local inputs, intermediate files and training outputs outside the checkout.

Use Python 3.10+, NumPy 2+, SciPy and PyTorch 2.6+ for the model code. Run the following from the repository root.

```sh
python full_sampling/replay_full.py
python personalized_sampling/check_workbook.py
python personalized_sampling/refit/replay_refit.py
python snapshot/example/verify.py
python -m unittest discover -s analysis -v
```

The first three commands check the released files without private inputs. The example regenerates synthetic segments for a separate FCN replay.

## Burden evaluation

To run the input-dependent checks, use external CSVs with one row per ID. The input file contains `id,fold,hatch,snapshot_72`, with a 72-character binary rhythm string. The reference file contains `id,reference` with burden as a fraction. Full-sampling replay requires only the ID and rhythm sequence and also accepts separate hourly columns `h01` through `h72`.

```sh
python full_sampling/replay_full.py --inputs /private/inputs.csv --references /private/references.csv
python personalized_sampling/check_workbook.py --inputs /private/inputs.csv --references /private/references.csv
python personalized_sampling/refit/replay_refit.py --inputs /private/inputs.csv --references /private/references.csv
python analysis/paired_statistics.py burden /private/references.csv full personalized --release --label reference --by-burden --egr personalized:full:selected
```

**Saved outputs.** The full-sampling replay checks each prediction to an absolute tolerance of 0.000002. The saved masks select 2,982 measurements across 120 participants. The personalized MAE of 0.04057 comes from comparing the saved predictions with the reference burdens.

**Open consistency issue.** In the archived inputs, participants with the same held-out fold, HATCH score and first snapshot had different second-hour decisions in 7 of 49 groups. A deterministic policy shared within each fold would give the same decision in each such group. The optional hour-two audit reports this discrepancy and exits with a failure status when it occurs. Its cause remains unresolved. See the [separate refit comparison](personalized_sampling/refit/) for the limits of model replay.

## AF snapshot classification

For the synthetic example, run `python snapshot/example/verify.py --retrain` to compare all five newly trained FCNs with the example weights. For independently supplied recordings, use [the MATLAB exporter](snapshot/export_snapshot_ppi.m) with Signal Processing Toolbox and Statistics and Machine Learning Toolbox. The accepted interval file needs `id,segment,fold,label,interval_index,time_s,ppi_ms`. Use pseudonyms, test folds 1 through 5 and binary ECG labels with 1 for AF. All segments from a participant must remain in the same fold.

```sh
python snapshot/snapshot_features.py /private/intervals.csv /private/features.csv
python snapshot/export_folds.py /private/features.csv /private/folds.csv
python snapshot/snapshot.py train /private/features.csv /private/new_checkpoints /private/predictions.csv
python snapshot/snapshot.py replay-oof /private/features.csv /private/new_checkpoints /private/replayed.csv
```

The exporter checks and extracts existing fold assignments. It copies IDs as supplied. A seed or aggregate confusion matrix alone cannot identify the original fold membership.

## Training and statistics

For a new burden training run, set `AF_INPUT_JSON` to an external JSON file with aligned arrays named `ids`, `x` (72 binary snapshots per participant), `y` (reference fraction), `hatch` and `fold`. Set `AF_RERUN_OUTPUT` to an empty directory outside this checkout and run `python personalized_sampling/train_burden.py`. The participant output contains IDs, fold numbers, predictions and masks. The program saves no hourly input trace.

The code consumes supplied test-fold assignments. The manuscript reports partition seed 42. Training uses seeds 42–46 and joint training adds 1,000 to each fold seed. The [statistical guide](analysis/README.md) documents the random streams, participant-level permutations, paired sign flips, Holm adjustment and bootstrap resampling.
