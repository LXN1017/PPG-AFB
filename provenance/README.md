# Data and model sources

## Figure 9 replay

**Original experiment.** The authors report that they trained the sampling policy used for Figure 9. The [training script](../personalized_sampling/train_burden.py) jointly updates the sampling policy and the Transformer and saves a paired checkpoint for each fold.

**Public replay file.** The [replay script](../personalized_sampling/fig9_replay.py) can reconstruct [fig9_posthoc_replay.pt](../personalized_sampling/fig9_posthoc_replay.pt) from the workbook. Its `fit` command solves for the decision coefficients using recorded logits, smoothed histories and measurement gaps. It derives the anonymous prior coefficients from HATCH totals and recorded priors. The file contains one policy without a Transformer or training-fold assignments.

The `verify` command checks the schedule against the same workbook. This check provides no burden predictions or independent validation of the trained model.

After the mandatory first measurement, the score is −3.8 + 100 × smoothed history + 18 × gap / 72. The replay uses the recorded prior for each display row and updates history only after a selected measurement. It compares the decisions with the released masks before computing coverage and transition statistics. Flipping the unmeasured FCN values checks that they have no effect.

The additional five-input check uses anonymous indicator positions. Twelve permutations agree with the same priors, so these coefficients cannot identify the clinical feature order. The original participant-level features and source workbook remain private.

Run from the repository root with the source workbook. The second and third commands optionally refit and verify a separate local copy.

```sh
python personalized_sampling/check_workbook.py --workbook /private/Fig9a_histogram_aligned.xlsx
python personalized_sampling/fig9_replay.py fit --workbook /private/Fig9a_histogram_aligned.xlsx --weights /private/replay.pt
python personalized_sampling/fig9_replay.py verify --workbook /private/Fig9a_histogram_aligned.xlsx --weights /private/replay.pt
```

## Test checkpoints

The [FCN test files](fcn_test/) use software-defined signals. The [archived paired checkpoints](archive/hatch_test/) use five indicators drawn uniformly from profiles consistent with each HATCH total. Their training inputs differ from the original clinical records. Use these files for software checks. They did not produce the published estimates or Figure 9 masks.

## Burden estimates and folds

The [estimates](../analysis/results/burden/) come from the supplied workbook. The fold assignments follow workbook order and burden strata. The original out-of-fold status remains unverified.

## Verification

```sh
python -m unittest provenance.test_assets
python provenance/example_inference.py --fold 1
```
