# Synthetic FCN training example

This example has 120 generated IDs (`EX001` through `EX120`) with five 30-second segments per ID. The [generator](generate.py) assigns class labels and produces pulse intervals using random draws. The [test folds](folds.csv) and [five FCNs](weights/) belong to this example only. The 149-person MIMIC-IV study and the clinical wristband study used different cohorts. Their original classification folds and FCN checkpoints are unavailable here.

| Setting | Value |
| --- | --- |
| Generator seed | 203 |
| Fold assignment seed | 42 |
| Participants per fold | 25, 24, 24, 24, 23 |
| Training seeds | 42, 43, 44, 45, 46 |
| Selected epochs in fold order | 123, 102, 60, 36, 58 |
| Input features | 11 PRV features |
| Hidden layers | 64 and 32 units with ReLU |
| Output | One logit, converted to a probability by sigmoid |

Each checkpoint stores the state dictionary, feature order, fold, selected epoch and training-fold median, mean and scale. Run from the repository root.

```sh
python snapshot/example/verify.py
python snapshot/example/verify.py --retrain
```

The first command regenerates the intervals in a temporary directory, extracts the features, checks all fold assignments and replays each held-out fold. The second also trains five FCNs from scratch and checks their predicted probabilities against the bundled models with an absolute tolerance of 0.000002.

The generator and training procedure reproduced the archived example assignments, all 45 parameter and preprocessing tensors and all 600 predictions on Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.15.0 on CPU. The public checkpoint files contain repacked copies of the verified tensors. Different software versions and hardware may affect retraining.
