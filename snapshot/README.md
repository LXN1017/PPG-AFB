# AF snapshot detection

Run the Python commands from the repository root. Use private paths for input records, participant assignments, predictions and new checkpoints.

## Signal quality and PRV features

Pass an upward-polarity, 30-second, 200 Hz PPG vector to `export_snapshot_ppi(raw)` in MATLAB. `quality_window.m` applies the fourth-order 0.5–8 Hz Butterworth bandpass in both directions, checks cycle coverage and combines kurtosis, skewness and harmonic concentration. Full screening requires coverage ≥ 0.80 and SQI ≥ 0.75. For wristband recordings, repeat a rejected acquisition at that hour. Each accepted hourly recording contributes one candidate snapshot.

For the component comparisons, pass `'without_kurtosis'`, `'without_skewness'`, `'without_harmonics'` or `'no_sqi'` as the second argument. A single removal renormalizes the retained weights. The no-SQI mode bypasses screening but still needs valid pulses to form PPIs. Keep the participant folds fixed across comparisons. In MATLAB, run `test_quality_window` from this directory for a numerical check.

Append `id,segment,fold,label` to each segment's `interval_index,time_s,ppi_ms` rows. Label AF as 1 and NSR as 0. Use one-based monitoring hours for the wristband segment IDs. For cross-dataset inference the target can omit both labels and folds.

```sh
python snapshot/snapshot_features.py private/intervals.csv private/features.csv
```

The default set has 11 features. Supply `--with-vlf` to the feature extractor and to the within-dataset FCN commands for the 12-feature comparison. For a single removal, use `--drop-feature RMSSD` or another retained feature on the FCN commands. Use a separate output directory for each run. The feature extractor preserves interval gaps and represents undefined sample entropy by NaN.

## Within-dataset evaluation

Use `fold` values 1–5 with one assignment per participant across all their segments. Each round holds out the indicated test fold and the next fold cyclically for validation. The other three folds train the FCN. The seeds are 42–46. Predictions are pooled across test folds. Use the same procedure separately on MIMIC-IV and Clinical Wristband.

```sh
python snapshot/snapshot.py train private/features.csv private/oof_models private/oof.csv
python snapshot/snapshot.py replay-oof private/features.csv private/oof_models private/replay.csv
python analysis/paired_statistics.py snapshot private/oof.csv fcn
```

## FCN test weights

The [signal source and fold guide](../provenance/README.md#fcn-test-weights) describes the [five test checkpoints and their matching folds](../provenance/fcn_test/). For MIMIC-IV evaluation, train on the corresponding source records.

## Cross-dataset evaluation

Train one FCN on the source training participants, select the checkpoint by source validation BCE and predict the independent target directly. Use disjoint source and target pseudonyms. Provide a CSV with header `id,partition` and one row per source participant, using `train` or `validation` for the 4:1 split. Without `--partition`, the script splits sorted participant IDs 4:1 using seed 42. Supply the original split to replay a specific training protocol. Both the partition and checkpoint are saved in the models directory.

```sh
python snapshot/snapshot.py train-cross private/mimic_iv.csv private/mimic_model private/wrist_predictions.csv --target private/wrist.csv --partition private/mimic_split.csv --hourly private/wrist_fcn.csv
python snapshot/snapshot.py predict-cross private/wrist.csv private/mimic_model private/wrist_replay.csv
python snapshot/snapshot.py train-cross private/wrist.csv private/wrist_model private/mimic_predictions.csv --target private/mimic_iv.csv --partition private/wrist_split.csv
```

The optional `--hourly` output contains `id,snapshot_72`. It requires a complete set of hours 1–72 for each target participant. For AF burden estimation, use the wristband predictions from the MIMIC-IV-trained FCN. The binary AF threshold is 0.5. In every protocol, training data alone determine feature medians, means and scales.

```sh
python -m unittest discover -s snapshot -v
```
