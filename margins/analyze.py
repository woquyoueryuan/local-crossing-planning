"""Recompute the locked static-strength comparison using whole-seed pairing."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from design import check, select, KEY, SHIFTS, OUT


def compare(folder):
    calibrated = select(pd.read_csv(folder/"calibration.csv"))
    data = pd.read_csv(folder/"evaluation.csv")
    check(data,range(395800,395824),["Envelope","EnvelopeStatic",calibrated])
    data["tight"] = (data.min_clearance < .1).astype(int)
    print("Evaluation, 216 starts per arm")
    print(data.groupby("method").agg(near=("near","sum"), tight=("tight","sum"),
        contacts=("collided","sum"), goals=("goal","sum"), D=("delivered","mean"),
        jerk=("jerk","mean")).to_string())
    print("Near counts by disturbance, 72 starts each")
    print(data.groupby(["method","shift"]).near.sum().unstack()[list(SHIFTS)])
    draws = np.random.default_rng(395824).integers(0,24,size=(10000,24))
    fields = ["near","collided","goal","delivered","jerk","tight"]
    for control in [calibrated,"EnvelopeStatic"]:
        def arm(name):
            return data[data.method==name].set_index(KEY).sort_index()[fields]
        diff = arm("Envelope")-arm(control)
        assert not diff.isna().any().any()
        print("Envelope minus",control,"(rates in percentage points)")
        for field in fields:
            scale = 1 if field in ("delivered","jerk") else 100
            seed = scale * diff[field].groupby(level="seed").mean().to_numpy()
            lo,hi = np.percentile(seed[draws].mean(axis=1),[2.5,97.5])
            print(f"{field:10s} {seed.mean():+.6f} [{lo:+.6f}, {hi:+.6f}]")
        print("Near discordances, Envelope only / control only",
              int((diff.near>0).sum()),int((diff.near<0).sum()))
        pivot = diff.near.unstack("shift")[list(SHIFTS)]
        for label in SHIFTS:
            seed = pivot[label].groupby(level="seed").mean().to_numpy()*100
            lo,hi = np.percentile(seed[draws].mean(axis=1),[2.5,97.5])
            print(f"{label:16s} {seed.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun",action="store_true")
    args = parser.parse_args()
    compare(OUT if args.rerun else Path(__file__).resolve().parent)
