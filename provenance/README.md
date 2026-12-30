# Data and model sources

## FCN test weights

The [FCN checkpoints](fcn_test/) use software-defined test signals. No patient recordings enter these tests. Each file carries `software_test_signals=True`. The `folds_sha256` field ties the weights to the `DEMO-` identifiers in [folds.csv](fcn_test/folds.csv).

## Personalized test weights

For each HATCH total, [hatch_profiles.py](hatch_profiles.py) draws one five-indicator profile uniformly from all compatible combinations. Multiple profiles can have the same score. These test inputs do not establish a participant's clinical history.

Each [paired checkpoint](hatch_test/) records `feature_source="uniform_draw_from_hatch"` and `profile_seed=42`. The profile seed controls the draws in sorted ID order. The separate `seed` field records the training seed.

## Burden estimates and folds

The [estimates](../analysis/results/burden/) come from the supplied workbook. The fold assignments follow workbook order and burden strata. The original out-of-fold status remains unverified.

## Verification

Run the following commands from the repository root to check the test files and run inference on two fixed cases.

```sh
python -m unittest provenance.test_assets
python provenance/example_inference.py --fold 1
```
