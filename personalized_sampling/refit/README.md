# Separate five-fold refit of the personalized sampling model

**These checkpoints come from a later training run. They do not reproduce the personalized sampling masks or burden predictions reported in the manuscript.** The [saved outputs](../workbook_personalized.csv) are a separate record. Use these weights to inspect or evaluate the refit and to check the discrepancy.

## What the files contain

Each `fold_N.pt` holds the Transformer and sampling policy fitted with fold N held out. The export contains the `model` and `policy` state dictionaries, the held-out `fold`, the hourly decay `gamma`, and the training cost weight `lam`. The export excludes optimizer state, training logs, identifiers, input sequences, masks, targets, and predictions. A SHA-256 check precedes CPU loading with `weights_only=True` and strict state-dictionary validation.

This run used the [published model architecture](../burden_architecture.py) with 72 hourly positions, six encoder layers, eight attention heads, a 128-dimensional representation, and a feed-forward width of 512. Each joint fit started from a separately trained, burden-stratified full-sampling model. The next fold in cyclic order was used for validation and the other three folds for training. Joint training used seeds 1042–1046.

All five refits used fixed values of γ = 0.95 and λ = 0.03. The training loss combined burden-stratified MSE and λ times the mean soft sampling weight. Checkpoint selection used unweighted validation MSE plus 0.01 times the fraction of hours selected by the binary policy. The fixed settings of this refit are distinct from the per-fold hyperparameter search described for the manuscript. Running the current training grid will not recreate this particular fit.

## Run the checks

From the repository root, use Python 3.10 or later, NumPy, and PyTorch 2.6 or later. No participant records are needed to check the five files and model structures.

```sh
python personalized_sampling/refit/replay_refit.py
```

For a prediction comparison, provide an authorized local CSV **outside the repository**. Its required columns are `id,fold,hatch,snapshot_72`. Use the same participant identifiers and held-out folds as the public output file, one row per participant. HATCH must be an integer from 0 to 7. Store each 72-hour sequence as a string of 72 zeros and ones, preserving leading zeros. The optional reference CSV requires `id,reference`, with reference burden on the 0–1 scale. If a fold column is included, it must match the public file.

```sh
python personalized_sampling/refit/replay_refit.py --inputs /private/inputs.csv
python personalized_sampling/refit/replay_refit.py --inputs /private/inputs.csv --references /private/references.csv
```

The script assigns each participant to the model for their held-out fold and recomputes the decisions sequentially. Saved masks and predictions are used only for comparison. The script reports aggregates and does not write any participant-level output. Do not upload the private CSVs.

## Comparison on the corresponding archived inputs

| Check | Observed value |
|---|---:|
| Selected hourly positions in the refit | 3,203 |
| Selected hourly positions in the saved masks | 2,982 |
| Different hourly decisions | 3,593 of 8,640 |
| Participants with identical 72-hour masks | 0 of 120 |
| Refit MAE against the supplied references | 0.08832847 |
| Saved-prediction MAE against the same references | 0.04056918 |

The last two rows use the same external reference burdens. The comparison leaves the cause of the discrepancy unresolved.
