# Participant-paired statistical analysis

This is a new implementation of the statistical procedures described in the
manuscript. It analyzes externally supplied held-out predictions. It contains
no study records, fitted models or saved study estimates. It cannot reconstruct
missing predictions, establish which model generated a file or verify historical
training settings.

Use Python 3.10+ and NumPy 1.22+ in a suitable environment. Run from this
directory.

```sh
python paired_statistics.py --help
python -m unittest -v
```

The command prints aggregate JSON. Use `--output path.json` to create a new file.
Undefined quantities appear as JSON `null`. No participant identifiers appear
in the report. The statistical tests use small mathematical examples. Release checks also verify the public CSV columns, fold alignment and the separation of the two cohorts.

## Evaluate the released burden predictions

Supply an external CSV containing only `id,reference` and optionally `fold`.
To compare the two saved predictions, run this command from the analysis directory.

```sh
python paired_statistics.py burden /path/to/references.csv full personalized --release --label reference --by-burden --egr personalized:full:selected --family full_vs_personalized
```

The script joins both public files by ID, checks the folds, derives measurement
counts from the masks and computes the comparison in memory. It does not run
the sampling policy. All participants must be present. Other comparisons
require the held-out predictions for each method as described below.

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

The following commands illustrate column names for user-supplied files. Run
each example only with the matching fields. Include all planned comparators
for a family in one call. The `--family` option labels that call. Different
calls never pool their p values. Supplying one method by itself gives descriptive
results only.

```sh
python paired_statistics.py snapshot segments.csv fcn svm knn rf cnn_lstm llm_a llm_b --family classifiers
python paired_statistics.py snapshot segments.csv sqi_variant --average fold-macro
python paired_statistics.py burden models.csv transformer fraction linear mlp cnn bilstm cnn_lstm no_pe one_head --family estimators
python paired_statistics.py burden weighted.csv weighted ordinary --by-burden --family loss
python paired_statistics.py burden strategies.csv personal uniform random --family matched_budget
python paired_statistics.py burden paired.csv full personal --label reference --egr personal:full:count --family sampling --seed 20261109
```

The default seed, 20261109, follows the public configuration's
`statistics_seed`. This sets the random streams for this implementation.
It does not establish which seed was used in any historical run. Record the
command, inputs, code version and software environment for each new analysis.
The script reports NumPy's version and uses PCG64 with separate streams for
the overall bootstrap, paired tests and each stratum. It sorts records by ID
and segment and shares resampling draws across models.

### Classification

The default pools all segments to compute sensitivity, specificity, PPV, NPV
and accuracy in percent. Each method also has pooled TP, FN, FP and TN counts.
The optional fold-macro setting computes each rate within each fold, then
takes the unweighted mean. If any fold has an undefined rate, the corresponding
macro rate is undefined. For a table mixing pooled and macro summaries, run
the respective rows separately. Do not compare unlike estimands.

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
has no interval. Strata do not introduce additional tests.

For a single prediction per person, the full-cohort report includes Pearson
correlation and Lin's concordance correlation using population moments,
Bland–Altman bias (prediction minus reference) and limits of agreement
(bias ± 1.96 times the sample standard deviation). Calibration regresses the
reference on predictions. The scatterplot regression reverses that direction.
The returned slopes and intercepts specify both fitted lines. Multiply burden
errors, intercepts, bias and limits by 100 to express them in percentage points.

For repeated sampling, provide columns such as `random__rep1,random__rep2`
and pass the name `random` on the command line. Omit a standalone `random`
column. The script averages absolute and squared errors across repetitions
within each person before aggregating or resampling. It omits correlations,
agreement and regression fits for those repeated columns. Each participant
must have a complete prediction for each repetition.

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
a single integer measurement count per participant between zero and
`--hours` (default 72). With repeated predictions, use this option only
when counts per person are fixed across repetitions.

The numerator is one minus total sampled measurements divided by total full
measurements. The denominator is the relative increase in MAE over the
specified full baseline. Both changes are reported as fractions. A zero
baseline MAE or negligible MAE change leaves EGR undefined. A negative EGR
can indicate improved MAE and should be read with the signed error change.
The report includes sample count statistics, error-direction counts and
individual EGR summaries for increased errors with a positive full error.
The favorable count includes people with fewer measurements and decreased
error plus those with increased error and individual EGR above one.
