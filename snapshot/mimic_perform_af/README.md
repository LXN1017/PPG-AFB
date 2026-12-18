# FCN checkpoints trained on MIMIC PERform AF

The five [checkpoints](weights/) use the repository's unchanged [11-feature FCN](../snapshot.py). They come from an independent training run on **MIMIC-III** data. The manuscript's MIMIC-IV classification experiment used a different cohort and segment annotations. These files cannot reproduce that experiment or its reported scores.

## Source and processing

We used the two WFDB archives in Peter H. Charlton's [MIMIC PERform Datasets](https://doi.org/10.5281/zenodo.6950488), derived from the MIMIC-III Waveform Database Matched Subset. The [dataset documentation](https://ppg-beats.readthedocs.io/en/stable/datasets/mimic_perform_af/) describes the manual AF and non-AF labels. Each window inherited its source recording's label. The archives remain available from the authors under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).

The source has 19 AF and 16 non-AF records. [Test folds](folds.csv) cover all 35 assigned participants, with seven per fold before screening. Pseudonyms and class-stratified fold assignments use separate NumPy random streams derived from seed 42. The next fold in cyclic order provides validation, and the other three provide training.

Each recording contributed forty nonoverlapping 30-second PPG windows. Of 1,400 windows, 58 had missing samples. We resampled the other windows from 125 to 200 Hz, then applied the existing [quality assessment](../quality_window.m) and [PPI extraction](../export_snapshot_ppi.m). A total of 592 windows from 28 people passed screening. Seven participants had no accepted windows.

| Test fold | People with usable windows | AF windows | Non-AF windows | Training seed | Selected epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 36 | 114 | 42 | 189 |
| 2 | 5 | 24 | 61 | 43 | 196 |
| 3 | 6 | 52 | 95 | 44 | 152 |
| 4 | 7 | 37 | 94 | 45 | 59 |
| 5 | 4 | 5 | 74 | 46 | 186 |

Each `fold_N.pt` stores network parameters, feature order, training-fold medians, means and scales, test fold and selected epoch. No individual waveforms, rhythm labels or predictions are included in these checkpoints.

## Replay and retrain

Place `mimic_perform_af_wfdb.zip` and `mimic_perform_non_af_wfdb.zip` from the linked dataset in an external directory. The preparation script checks both published MD5 values. Use the same empty working directory throughout the steps below, replacing the paths as appropriate. Start from the repository root.

```sh
python snapshot/mimic_perform_af/prepare_perform.py /data/archives /private/perform
```

In MATLAB with Signal Processing Toolbox and Statistics and Machine Learning Toolbox, run the following from the repository root.

```matlab
addpath(fullfile(pwd,'snapshot','mimic_perform_af'))
extract_intervals(fullfile(pwd,'snapshot'),'/private/perform')
```

Then extract features and replay the saved models. The final command trains a new set of five models in a separate directory.

```sh
python snapshot/snapshot_features.py /private/perform/intervals.csv /private/perform/features.csv
python snapshot/snapshot.py replay-oof /private/perform/features.csv snapshot/mimic_perform_af/weights /private/perform/replayed.csv
python snapshot/snapshot.py train /private/perform/features.csv /private/perform/new_models /private/perform/predictions.csv
```

We used MATLAB R2018a, Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.15.0 on CPU. Replaying the saved models reproduced all 592 held-out predictions in this environment.
