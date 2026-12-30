# Participant-paired statistical analysis

Section IV-C uses pooled held-out predictions and participant-level inference.
The personalized policy returns a single prediction and a single integer
measurement count for each participant. Only the random comparator in
Section IV-L uses 100 repetitions.

Use Python 3.10+ and NumPy 2+, SciPy and PyTorch 2.6+ in a suitable environment. Run from this
directory.

```sh
python paired_statistics.py --help
python -m unittest -v
```

The command prints aggregate JSON. Use `--output path.json` to save the report.
Undefined quantities appear as JSON `null`. No participant identifiers appear
in the report. Unit tests check the formulas against known values. Release checks compare mask totals and published table entries.

## Analyze a training run

The burden training script writes a private `repeated.csv` with one row per
participant. In the commands below, replace `run/repeated.csv` with that
file's path. Use the same run for all models in a comparison.

Full versus personalized sampling (Section IV-J), with HATCH subgroups (Section V-A):

```sh
python paired_statistics.py burden run/repeated.csv full personalized --label reference --egr personalized:full:selected --by-hatch --family sampling
```

With the training option `--model-comparisons`, compare loss functions by
reference burden (Table VI). The single-head policy in Table VII uses its
own full-sampling model for EGR.

```sh
python paired_statistics.py burden run/repeated.csv full full_mse --label reference --by-burden --family loss
python paired_statistics.py burden run/repeated.csv personalized_single --label reference --egr personalized_single:full_single:personalized_single_count
```

With the training option `--comparisons`, the two matched-budget ablations
in Table VII and the two non-adaptive comparators in Table VIII are separate
comparisons. `--matched-budget` checks each total against the specified budget.
It never modifies the selected measurements. Use the actual budget for a new run.

```sh
python paired_statistics.py burden run/repeated.csv personalized static_matched dynamic_matched --label reference --egr personalized:full:selected --egr static_matched:full:static_matched_count --egr dynamic_matched:full:dynamic_matched_count --matched-budget 2982 --family matched_ablations
python paired_statistics.py burden run/repeated.csv personalized uniform random --label reference --egr personalized:full:selected --egr uniform:full:uniform_count --egr random:full:random_count --matched-budget 2982 --family matched_strategies
```

## Burden workbook files

See the [file guide](results/burden/) for the paired estimates, fold assignments and verification commands.

## Evaluate the archived burden predictions

Supply an external CSV containing only `id,reference` and optionally `fold`.
To compare the two saved predictions, run this command from the analysis directory.

```sh
python paired_statistics.py burden /path/to/references.csv full personalized --archive-dir /private/archive --label reference --by-burden --egr personalized:full:selected --family full_vs_personalized
```

The `--archive-dir` flag pairs `full_sampling/full_oof.csv` and
`personalized_sampling/workbook_personalized.csv` from a separate private directory by participant ID, verifies
the folds, and counts the selected hours in the accompanying masks.
The output source is `archived_prediction_pair`. Figure display order is not a
participant ID. The command uses the masks stored alongside those predictions.

## Prepare the input

Use UTF-8 CSV with a header. Each method has its own prediction column and all
methods in a comparison must cover the same held-out observations. Pair records
by their keys before running the script. Confirm that labels, folds and endpoints
agree before merging. Use ground truth from the reference assessment. An aggregate
confusion matrix or published error summary cannot support paired inference.

| Task | Required columns | Rules |
|---|---|---|
| `snapshot` | `id,segment,label` and binary method columns | One row per unique participant and segment pair. Use 1 for AF and 0 for non-AF. |
| `burden` | `id,label` and burden method columns | One row per participant. Labels and predictions are fractions in [0, 1]. |

Use `--label reference` if the ground truth column is called `reference`. The
first method after the CSV path is the **comparison reference**, distinct from
ground truth. An optional `fold` column must assign each participant to a single
test fold. Supply it to check the number of folds. It is required for
`--average fold-macro`. Check that the cohort and number of folds match the
analysis you intend to run. The script cannot detect leakage during training.

## One comparison family per call

Use the column names in your CSV file. Include all planned comparators
for a family in one call. The `--family` option labels that call. Different
calls never pool their p values. Supplying one method by itself gives descriptive
results only.

```sh
python paired_statistics.py snapshot segments.csv fcn svm rf adaboost cnn_lstm llm_a llm_b --family classifiers
python paired_statistics.py snapshot retained_segments.csv sqi_variant
python paired_statistics.py burden models.csv transformer fraction linear mlp cnn bilstm cnn_lstm no_pe one_head --family estimators
python paired_statistics.py burden weighted.csv weighted ordinary --by-burden --family loss
python paired_statistics.py burden paired.csv full personal --label reference --egr personal:full:count --family sampling --seed 20261109
```

The default seed, 20261109, follows the public configuration's
`statistics_seed`. It controls statistical resampling only.
The script reports NumPy's version and uses PCG64 with separate streams for
the overall bootstrap, paired tests and each stratum. It sorts records by ID
and segment and shares resampling draws across models.

### Classification

Tables II and III use pooled sensitivity, specificity, PPV, NPV and accuracy
in percent. Each method also has pooled TP, FN, FP and TN counts. Supply a
separate held-out file per SQI configuration when the retained segments differ.
The optional fold-macro setting computes each rate within each fold, then
takes the unweighted mean. If any fold has an undefined rate, the corresponding
macro rate is undefined. Use pooled rates for the manuscript.

The contrast is comparator ACC minus reference ACC in percentage points.
For each participant the code sums the differences in correctness across
that person's segments, using equal segment weights for pooled ACC or equal
fold weights for macro ACC. A single random sign swaps the classifier labels
for **every segment of that participant together**. This preserves clustering
without giving equal weight to participants with different segment counts
in the pooled estimate.

### Burden estimation and agreement

The contrast is comparator MAE minus reference MAE in fraction units. Each
participant supplies one paired absolute-error difference. A positive contrast
means higher error for the comparator. MAE and RMSE intervals use 10,000
participant bootstrap samples with replacement. A resampled row retains
the paired reference and all predictions. The script computes RMSE inside
each resample and reports the 2.5th and 97.5th percentiles with linear
interpolation. With `--by-burden`, errors and intervals are also computed
within low (<0.05), intermediate (0.05 through 0.20 inclusive) and high (>0.20)
reference-burden groups. Empty groups have no estimates, and a group of one
has no interval. `--by-hatch` uses the integer `hatch` column to summarize
the observed groups 0–2, 3–4 and 5–6. A score of 7 is outside those groups.
When EGR is requested, each group's baseline MAE and measurement total
use exactly the same participants as its sampled model. Strata do not
introduce additional tests.

For a single prediction per person, the full-cohort report includes Pearson
correlation and Lin's concordance correlation using population moments,
Bland–Altman bias (prediction minus reference) and limits of agreement
(bias ± 1.96 times the sample standard deviation). Calibration regresses the
reference on predictions. The scatterplot regression reverses that direction.
The returned slopes and intercepts specify both fitted lines. Multiply burden
errors, intercepts, bias and limits by 100 to express them in percentage points.

For the random comparator use `random__rep1` through `random__rep100`
and pass `random` on the command line. The script averages absolute and
squared errors within each participant before summarizing, bootstrapping
or testing. It computes PCC and CCC separately for each repetition and
then averages them. Agreement limits and regression fits use single-run
methods only.

### Paired tests and adjustment

Both endpoints use 50,000 random assignments in this implementation. The
two-sided p value is `(extreme + 1) / 50001`, counting absolute statistics
at least as large as the observed value with a floating-point tolerance of
1e-14. Holm adjustment is applied across all comparators within the invocation.
Use the adjusted values at the manuscript's 0.05 significance level.
The randomization test assumes exchangeability within pairs under the null,
or sign symmetry of the participant-level differences for the sign-flip test.

### Sampling efficiency

Use `--egr SAMPLED:FULL:COUNT_COLUMN` once per sampled method. The sampled
method must be among the listed models. The named full method can be a
separate column used only as that model's baseline and then adds no test to
the family. Use a corresponding full baseline for each architecture. Supply
a single integer measurement count per participant from 1 through
`--hours` (default 72). For a single-run method, a column ending in
`_72` can supply a binary mask instead. Each string starts with 1 and
contains exactly 72 digits. A selected hour contributes one count even
if acquisition was repeated for quality control. Random counts can be
supplied as a fixed column or as 100 matching integer columns such as
`random_count__rep1` through `random_count__rep100`. Each participant's
count must be the same in every repetition.

The numerator is one minus total sampled measurements divided by total full
measurements. The denominator is the relative increase in MAE over the
specified full baseline. Both changes are reported as fractions and
computed from the unrounded errors. A zero
baseline MAE or negligible MAE change leaves EGR undefined. A negative EGR
can indicate improved MAE and should be read with the signed error change.
The report includes sample count statistics, error-direction counts and
individual EGR summaries for increased errors with a positive full error.
The favorable count includes people with fewer measurements and decreased
error plus those with increased error and individual EGR above one.
