"""Generate independent short PPI series for a software training example."""
import csv
from pathlib import Path
import numpy as np

def generate(base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(203)
    fold_rng = np.random.default_rng(42)
    with (base/"intervals.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["id","segment","fold","label","interval_index","time_s","ppi_ms"])
        for label, people in [(0,96),(1,24)]:
            folds = fold_rng.permutation(np.arange(people)%5+1)
            for person, fold in enumerate(folds):
                ident = f"EX{person+(96 if label else 0)+1:03}"
                mean = rng.uniform(.64,.98)
                between = rng.normal(0,.02)
                for seg in range(5):
                    amp = max(.018, (.09 if label else .045) + between + rng.normal(0,.022))
                    phi = rng.uniform(0,2*np.pi)
                    freq = rng.uniform(.14,.32)
                    noise = 0.
                    t = 0.
                    i = 0
                    while True:
                        noise = .12*noise + rng.normal(0,amp*(1.15 if label else .6))
                        ppi = np.clip(mean + rng.uniform(.025,.07)*np.sin(2*np.pi*freq*t+phi) + noise,.32,1.65)
                        t += ppi
                        if t>30:
                            break
                        writer.writerow([ident,seg+1,int(fold),label,i+1,round(t,6),round(ppi*1000,4)])
                        i += 1



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_folder", type=Path)
    generate(parser.parse_args().output_folder)
