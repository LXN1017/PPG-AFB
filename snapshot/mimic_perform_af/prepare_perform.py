"""Prepare all forty nonoverlapping 30 s windows per MIMIC PERform AF record in a private directory.

Use the two unmodified WFDB zip files from https://doi.org/10.5281/zenodo.6950488.
Reads the PPG channel. Labels come from the source AF and non-AF groups.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.io import savemat

ARCHIVES = [
    ("mimic_perform_af_wfdb.zip", "4bafa5bbb74848e9a9f32028df7e26b1", 19, 1),
    ("mimic_perform_non_af_wfdb.zip", "a80b8869dbd921a40ad445c1bc090e27", 16, 0),
]


def ppg(z, name):
    header = z.read(name).decode().splitlines()
    _, channels, fs, rows = header[0].split()
    assert fs == "125" and rows == "150001"
    fields = header[1].split()
    assert fields[8] == "PPG," and fields[1] == "16"
    gain, baseline = re.fullmatch(r"([\d.]+)\((-?\d+)\)/NU", fields[2]).groups()
    raw = z.read(str(Path(name).with_name(fields[0]).as_posix()))
    d = np.frombuffer(raw, dtype="<i2").reshape(int(rows), int(channels))[:, 0]
    assert int(d[0]) == int(fields[5])
    assert int(d.sum()) % 65536 == int(fields[6]) % 65536
    x = (d.astype(float) - int(baseline)) / float(gain)
    x[d == -32768] = np.nan
    return x[:150000].reshape(40, 3750)


def prepare(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise ValueError("Choose an empty private output directory")
    # Independent streams for pseudonyms and stratified test folds.
    id_rng, fold_rng = [np.random.default_rng(seed)
                                    for seed in np.random.SeedSequence(42).spawn(2)]
    ids = iter(id_rng.permutation(np.arange(1, 36)))
    segments, rows = [], []
    offset = 0
    for filename, checksum, n, label in ARCHIVES:
        path = source / filename
        if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Unexpected archive hash for " + filename)
        with ZipFile(path) as z:
            names = sorted(k for k in z.namelist()
                           if k.endswith(".hea") and not Path(k).name.startswith("._"))
            assert len(names) == n
            folds = fold_rng.permutation((np.arange(n)+offset) % 5 + 1)
            offset += n
            for name, fold in zip(names, folds):
                pid = f"MP{next(ids):03d}"
                windows = ppg(z, name)
                for j in range(40):
                    rows.append([pid, j+1, int(fold), label])
                    segments.append(windows[j])
    with (dest/"candidates.csv").open("x", newline="", encoding="utf8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "segment", "fold", "label"])
        wr.writerows(rows)
    savemat(dest/"windows.mat", {"raw": np.asarray(segments)})
    print(f"Read {offset} source records. Selected {len(rows)} windows before screening.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    prepare(args.source, args.dest)
