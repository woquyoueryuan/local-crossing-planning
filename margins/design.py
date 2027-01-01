"""Fixed schedules and selection rule for the static-strength comparison."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/margins"
GRID = {"Onset105": ("1.05", 125), "Onset120": ("1.20", 125), "Double": (".90", 250)}
SCENES = ("highway_cutin", "onramp_merge", "braking_wave")
SHIFTS = ("shift_behavioral", "shift_multimodal", "shift_sensor")
KEY = ["seed", "scenario", "shift"]
FIELDS = ["min_clearance", "near", "collided", "goal", "delivered", "jerk"]


def check(frame, seeds, methods):
    wanted = pd.MultiIndex.from_product([seeds, SCENES, SHIFTS, methods], names=KEY+["method"])
    index = frame.set_index(KEY+["method"]).index
    assert index.is_unique and index.sort_values().equals(wanted.sort_values())
    assert frame[FIELDS].notna().all().all()
    assert (frame.near == (frame.min_clearance < .5)).all()
    assert (frame.collided <= frame.near).all()


def select(calibration):
    check(calibration, range(93000,93012), list(GRID))
    old = pd.read_csv(ROOT/"evidence/shift.csv")
    old = old.loc[(old.panel=="r4_main") & old.scenario.isin(SCENES) &
                  old.method.isin(["Envelope","EnvelopeStatic"])]
    check(old, range(93000,93012), ["Envelope","EnvelopeStatic"])
    table = pd.concat([old,calibration]).groupby("method").agg(
        near=("near","sum"), contacts=("collided","sum"), goals=("goal","sum"),
        D=("delivered","mean"), jerk=("jerk","mean"))
    print(table.to_string(), flush=True)
    target = table.loc["Envelope"]
    ranks = {}
    for i,name in enumerate(GRID):
        row = table.loc[name]
        delta = abs(row.D-target.D)
        excess = max(row.contacts-target.contacts,0)
        if excess==0 and delta <= .005:
            ranks[name] = (0, row.near, delta, i)
        else:
            ranks[name] = (1, excess, delta, row.near, i)
    chosen = min(ranks,key=ranks.get)
    print("Selected", chosen, "eligible", ranks[chosen][0]==0, flush=True)
    return chosen
