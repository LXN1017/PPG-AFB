# AF snapshot classifier

The [fully connected network](../snapshot.py) maps 11 PRV features to a single logit through two ReLU hidden layers of 64 and 32 units. A sigmoid converts the logit to an AF probability. The decision threshold is 0.5.

## Weights

[Fold 1](weights/fold_1.pt) · [Fold 2](weights/fold_2.pt) · [Fold 3](weights/fold_3.pt) · [Fold 4](weights/fold_4.pt) · [Fold 5](weights/fold_5.pt)

Each checkpoint contains the network weights, feature order, training-fold medians, means and scales, fold number and selected epoch.

These weights come from independent training on [Charlton’s MIMIC PERform AF dataset](https://doi.org/10.5281/zenodo.6950488) ([ODbL](https://opendatacommons.org/licenses/odbl/1-0/)). The manuscript’s MIMIC-IV study used a different cohort.
