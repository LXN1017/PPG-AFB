# PPG-AFB

Supporting materials for *PPG-AFB: Resource-Efficient Atrial Fibrillation Burden Estimation from Intermittent Photoplethysmography Snapshots*.

## Aggregate data

The six numbered CSV files in `data/` transcribe the reported manuscript tables. Snapshot classification and 72-hour burden regression are separate tasks. MAE and RMSE in the burden tables use a 0–1 scale. Asterisks in Table IV mark models whose WAPE and CCC were estimated from assumed reference and prediction moments. The manuscript also describes single-factor WAPE in Table V as approximate. Table I reports five-fold macro-averages and distinguishes remote LLM response time from local inference time.

`data/rhythm_transitions.csv` contains event counts for Figure 8(b,c). Divide the sampled or observed count by the event count in the same row. The unit is a transition, and an individual can contribute multiple transitions. These values describe an offline replay. The figure's source schedule incorporates six added AF-positive snapshots, six added measurements in the following hours and six compensating removals elsewhere.

## Code and inputs

- **Signal quality.** In MATLAB, add `code/` to the path and call `quality_window(raw)` with one 30-second, 200 Hz PPG vector oriented with positive systolic peaks. The function returns the filtered waveform, coverage, normalized components, combined SQI and acceptance flag. It uses the Signal Processing and Statistics and Machine Learning toolboxes.
- **Burden estimation.** `code/train_burden.py` supplies a reference full-sequence Transformer training and personalized-policy fine-tuning pipeline from the project's earlier implementation. It uses NumPy and PyTorch with CPU support. Set `AF_INPUT_JSON` to a local JSON file with aligned arrays: `ids` (record identifiers), `x` (72 binary snapshots per record), `y` (reference burden from 0 to 1), `hatch` (integer score 0–7), and `fold` (participant-independent integers 1–5). Run `python code/train_burden.py`. Training, validation and test partitions rotate across five folds. The associated reference configuration is in `code/config.json`. Use a fresh local output directory via `AF_RERUN_OUTPUT` for each dataset and configuration because the script resumes saved checkpoints. This earlier training implementation has not been verified to reproduce the manuscript's final model weights or reported performance.
- **Rhythm-transition analysis.** Run `python code/rhythm_summary.py hourly.csv summary.csv` using a local CSV with columns `id,hour,af,selected`, one row per participant-hour. Hours range from 1 to 72 and the last two columns are binary. The event window excludes the mandatory first measurement. Only aggregates are written.

## Availability

This release contains aggregate results and the code listed above. Participant-level recordings, original Holter annotations, sampling masks, fold assignments, per-participant predictions and trained checkpoints are outside this public release. The aggregate tables alone do not permit independent reconstruction of the original training or patient-level statistical tests. Access to the external MIMIC-IV Waveform Database is administered by [PhysioNet](https://physionet.org/content/mimic4wdb/0.1.0/).
