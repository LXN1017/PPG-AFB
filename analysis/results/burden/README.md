# AF burden estimates and fold assignments

[Data sources and limits of fold verification](../../../provenance/README.md#burden-estimates-and-folds)

[predictions.csv](predictions.csv) contains the workbook estimates on a 0–1 scale. Join [folds.csv](folds.csv) by `id`. The fold assignments were derived from workbook order and burden strata. Do not join these files to Figure 9(a) by row position.

Run the first command from the repository root to check the file schemas, ID correspondence, fold sizes and value ranges. The second also calculates agreement and error metrics using a private CSV with columns `id,reference` in the same release IDs and units. Include `selected` (1–72) as a third column for efficiency metrics.

```sh
python analysis/verify_burden_files.py
python analysis/verify_burden_files.py --references /private/references.csv
```
