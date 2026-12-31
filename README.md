# PPG-AFB

AF snapshot detection, 72-hour AF burden estimation and personalized PPG sampling.

## Manuscript results and masks

Tables II–VIII come from the revised manuscript. The accompanying workbooks supply the paired estimates and sampling masks.

| File | Contents |
| --- | --- |
| [Manuscript tables](analysis/results/reported/) | Tables II–VIII in CSV format. |
| [Burden test folds](analysis/results/burden/folds.csv) | Five test folds derived from workbook order and burden strata, 24 rows per fold. [Source and verification limits](provenance/README.md#burden-estimates-and-folds). |
| [Burden estimates](analysis/results/burden/predictions.csv) | Paired full and personalized estimates from the author-supplied results workbook, expressed as fractions. |
| [Figure 9(a) masks](personalized_sampling/fig9a_masks.csv) | 120 display rows. The 72 bits in `selected_72` run from hour 1 to hour 72. A 1 denotes a selected measurement. Read this column as text. |
| [Workbook summary](analysis/results/fig9_workbook.json) | Measurement counts, ECG-positive coverage, FCN counts and rhythm-transition statistics computed from the supplied workbook. |
| [Statistical methods](analysis/README.md) | Paired tests, confidence intervals, agreement, calibration and efficiency. |

The workbook gives 2,982 selected hours out of 8,640 (24.85 ± 9.44 per participant) and 795 of 1,251 ECG-positive hours covered. Display row numbers preserve figure order and have no participant or fold mapping.

Join the two burden files by their random `id` keys. The [file guide](analysis/results/burden/) covers verification with and without private references.

## Model architectures and weights

| Model | Architecture | Weights and training inputs |
| --- | --- | --- |
| AF snapshot detector | [FCN with 11 PRV features](snapshot/snapshot.py) | [Five FCN test checkpoints and folds](provenance/fcn_test/). |
| Full-sampling burden estimator | [Eight-head Transformer](personalized_sampling/burden_architecture.py) | [Five checkpoints](full_sampling/weights/) retrained on full 72-hour snapshot sequences. |
| Personalized sampling | [Hourly sampling policy](personalized_sampling/burden_architecture.py) | [Training code](personalized_sampling/train_burden.py) jointly optimizes the sampling policy and the burden estimator. |
| Personalized burden estimation | [Five-feature policy and Transformer](personalized_sampling/burden_architecture.py) | [Archived paired test checkpoints](provenance/archive/hatch_test/) from five separate runs. |

The authors report that they trained the sampling policy used for Figure 9. The separate [Figure 9 replay file](personalized_sampling/fig9_posthoc_replay.pt) contains coefficients recovered from the workbook to check the recorded schedule. See [replay and checkpoint sources](provenance/README.md#figure-9-replay).

Retraining writes predictions and masks to a private output directory. The published metrics are never used in optimization or model selection.

## Setup and verification

Use Python 3.10+, NumPy 2+, SciPy, PyTorch 2.6+ and openpyxl 3.1+. Run from the repository root. The MATLAB acquisition and feature pipeline is described in the [snapshot guide](snapshot/README.md).

```sh
python analysis/verify_burden_files.py
python personalized_sampling/check_workbook.py
python full_sampling/replay_full.py
python -m unittest discover -s analysis
python -m unittest discover -s personalized_sampling
python -m unittest discover -s snapshot
python -m unittest provenance.test_assets
```

The default mask check loads the replay weights and summarizes the public CSV. Full decision replay requires the private workbook with the recorded priors and FCN outputs. To run the replay and verify the exported files, use the following commands.

```sh
python personalized_sampling/check_workbook.py --workbook /private/Fig9a_histogram_aligned.xlsx
python analysis/manuscript_tables.py /private/main.tex
python analysis/fig9_workbook.py /private/Fig9a_histogram_aligned.xlsx
```

## Model and training

The FCN uses 11 PRV features. Within-dataset experiments use separate participant-independent five-fold splits. For cross-dataset evaluation, train one FCN on a 4:1 participant split of the source dataset and apply it to the independent target dataset.

The full-sampling estimator uses six Transformer layers, eight attention heads and sinusoidal positions. The personalized policy learns a prior from five clinical indicators. Prior-smoothed rhythm history and the elapsed time since the previous measurement determine each subsequent sampling probability. Joint training uses soft decisions, temporal decay 0.02 and cost weight 0.1. Inference always selects hour 1 and uses a threshold of 0.5 thereafter. Only selected FCN outputs enter subsequent sampling decisions.

Supply a private JSON file with aligned arrays `ids`, `fold` (1–5), `x` (72 binary FCN outputs per participant), `y` (Holter reference fractions) and `clinical_features` (five binary indicators in [configuration order](personalized_sampling/config.json)). Use a new private output directory for each run. The training scripts save local checkpoints, predictions and fold metadata there.

```sh
python personalized_sampling/train_burden.py --input /private/cohort.json --output /private/full --full-only
python personalized_sampling/train_burden.py --input /private/cohort.json --output /private/run --full-weights /private/full --comparisons --model-comparisons
python analysis/paired_statistics.py burden /private/run/repeated.csv full personalized --label reference --egr personalized:full:selected --by-burden --by-hatch
python analysis/compare_burden.py /private/run/repeated.csv
```

The first command needs only `ids`, `fold`, `x` and `y`. The second trains the personalized model, ablations and non-adaptive comparators. Omitting `--full-weights` trains the full estimator from scratch. To replay the same split, replace `--full-weights /private/full` with `--evaluate-only /private/run` and choose a fresh output path. The comparison command reports computed and published point estimates for available methods, and exits with status 1 for differences.

The matched ablations use the complete policy's observed fold-hour counts. Uniform and random sampling use the same total budget with counts balanced across participants. Only the random comparator repeats inference 100 times. The optional `--budget 2982` checks the total observed for the complete policy.

For the sensitivity experiment, supply the same cohort and folds with ECG reference labels in `x` instead of FCN outputs. The schedule is recomputed for every perturbed sequence.

```sh
python analysis/sensitivity.py --ecg-input /private/ecg.json --models /private/run --output /private/sensitivity.json
```

## Five-feature training and weights

The clinical input order is hypertension, age ≥75, COPD, prior TIA or stroke, and heart failure. The policy learns five independent coefficients and a bias. Only the five binary indicators enter the prior. The HATCH total (weights 1, 1, 1, 2, 2) is used for stratified reporting and to check consistency when both fields are supplied.

The [full-sampling weights](full_sampling/weights/) are five retrained Transformer state dictionaries. To export tensors from the private runs above, use the following commands.

```sh
python personalized_sampling/export_weights.py /private/full /private/new_full_weights full
python personalized_sampling/export_weights.py /private/run /private/new_personalized_weights personalized
```

Use `load_pair(path)` from [export_weights.py](personalized_sampling/export_weights.py) for five-feature inference. Raw recordings, clinical covariates, reference labels and original identifiers remain private.
