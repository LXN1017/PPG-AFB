# Data and model sources

## Burden estimates and folds

The [estimates](../analysis/results/burden/) come from the supplied workbook. The fold assignments follow workbook order and burden strata. The original out-of-fold status remains unverified.

## Verification

Run the following commands from the repository root to check the test files.

```sh
python -m unittest provenance.test_assets
python provenance/example_inference.py --fold 1
```
