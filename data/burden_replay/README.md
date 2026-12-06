# Archived burden replay records

These are pseudonymized historical reconstruction records. The archive documents that the reference targets were reconstructed from a seeded plotting script and that the hourly inputs were adjusted. The released full-sampling checkpoints come from a subsequent five-fold refit using those fixed inputs and labels; the refit used ordinary mean squared error. Replaying the reported Table V point estimates on these records does not validate the clinical origin of the labels or establish that the checkpoints came from the original clinical training run.

* `full_oof.csv` contains one record per held-out example. The columns are a release-specific ID, the held-out fold (1–5), the archived reference burden and full prediction (fractions), and 72 binary hourly rhythm states (`h01` through `h72`). The five state dictionaries in `models/full_sampling` pair with this file and `code/replay_full.py`. The stored positional encoding is included in each state dictionary. Running the script from the repository root verifies every prediction at absolute tolerance 0.000002.
* `workbook_personalized.csv` is a separate workbook export. Each row contains the same release ID, the aligned archive fold, reference burden, HATCH score, saved prediction, selected count, and the full rhythm and selection sequences as 72-character binary strings in hour order. Read both sequence columns as strings to preserve leading zeros. The count is the sum of the selection sequence. A zero selection indicates a missing measurement even if the full hourly record is AF positive.

The workbook has 2,982 selected positions (24.85 per record, sample SD 9.44) and saved-prediction MAE 0.04057. These are descriptive workbook summaries. The archived policy naturally produced a different mask (sample SD 2.82); feeding the workbook mask to the archived estimator gives MAE about 0.0521. The saved workbook predictions therefore cannot be represented as reproduced model outputs for that mask. No personalized checkpoints are included. The policy in `code/burden_architecture.py` implements the manuscript equations for new runs. The historical full-sampling refit uses `code/replay_full.py` to load its original parameter names.

From the repository root:

```sh
python code/replay_full.py data/burden_replay/full_oof.csv
python code/check_workbook.py data/burden_replay/workbook_personalized.csv
```
