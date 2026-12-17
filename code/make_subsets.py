"""
make_subsets.py
Creates smaller copies of studentVle.csv for the Size-Up and Scale-Up tests.
It samples whole student registrations (all clicks of a student stay together),
so the X% file has about X% of the click rows. Smaller sets are inside bigger ones.

Usage:  python code/make_subsets.py 10 20 40 80
Creates data/studentVle-10.csv, data/studentVle-20.csv, ...
"""
import os
import sys
import numpy as np
import pandas as pd

KEYS = ["code_module", "code_presentation", "id_student"]


def main(argv):
    pcts = sorted({int(p) for p in argv if int(p) < 100})
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_dir, "data")

    print("Reading studentVle.csv ...")
    vle = pd.read_csv(os.path.join(data_dir, "studentVle.csv"))
    regs = vle[KEYS].drop_duplicates().reset_index(drop=True)
    order = np.random.default_rng(42).permutation(len(regs))
    regs = regs.iloc[order].reset_index(drop=True)
    regs["rank"] = np.arange(len(regs)) / len(regs)
    vle = vle.merge(regs, on=KEYS)

    for p in pcts:
        out = os.path.join(data_dir, f"studentVle-{p}.csv")
        part = vle[vle["rank"] < p / 100].drop(columns="rank")
        part.to_csv(out, index=False)
        print(f"{p:3d}%  rows={len(part):>10,}  ({len(part) / len(vle):.1%} of all clicks)  -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
