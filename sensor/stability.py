"""Exploratory selection sensitivity using calibration.csv alone.

Each resample preserves all nine cells and six configurations of every
drawn seed. The analysis never writes a selection or changes a policy.
Use --rerun to read regenerated calibration drives from results/sensor.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import design


HERE = Path(__file__).resolve().parent
RNG_SEED = 486016
N_DRAWS = 10_000


def rank(rows, draws):
    """Apply the design.py ranking to complete seed blocks with multiplicity."""
    def values(field, sensor=False):
        data = rows[rows["shift"] == "shift_sensor"] if sensor else rows
        blocks = data[field].to_numpy().reshape(len(design.CAL), -1)
        return blocks[draws].reshape(len(draws), -1)

    def deficits(sensor):
        return (np.maximum(0.89 - values("delivered", sensor).mean(axis=1), 0)
                + np.maximum(0.60 - values("goal", sensor).mean(axis=1), 0))

    loss = deficits(False) + deficits(True)
    contacts = values("contact50").sum(axis=1)
    sensor_contacts = values("contact50", True).sum(axis=1)
    risk = (values("near50").sum(axis=1) + 2 * contacts
            + 3 * (values("near50", True).sum(axis=1) + 2 * sensor_contacts))
    return (loss, risk, contacts, sensor_contacts, -values("goal").sum(axis=1),
            -values("delivered").mean(axis=1), values("jerk").mean(axis=1))


def select(data, draws):
    result = {}
    for method in ("G", "C"):
        tags = sorted(tag for tag in design.CONFIGS if tag.startswith(method + "_"))
        keys = np.array([rank(data[data.tag == tag], draws) for tag in tags])
        # Stable sorting preserves the final lexical tag tie-break.
        winner = np.lexsort(keys[:, ::-1, :].transpose(1, 2, 0), axis=-1)[:, 0]
        result[method] = np.asarray(tags)[winner]
    return pd.DataFrame(result)


def summarize(label, choices, original):
    print(f"\n{label} ({len(choices)} selections)")
    settings = sorted({tag[2:] for tag in design.CONFIGS})
    pair = choices.apply(lambda column: column.str[2:])
    counts = pd.crosstab(pair.G, pair.C).reindex(index=settings, columns=settings, fill_value=0)
    print("Joint counts by setting, G rows and C columns")
    print(counts.to_string())
    print("Marginal counts")
    print(pd.DataFrame({"G": counts.sum(axis=1), "C": counts.sum(axis=0)}).to_string())
    for name, hit in [
        ("Same setting in both arms", pair.G == pair.C),
        ("Original G", choices.G == original["G"]),
        ("Original C", choices.C == original["C"]),
        ("Both original selections",
         (choices.G == original["G"]) & (choices.C == original["C"])),
    ]:
        print(f"{name}: {hit.sum()}/{len(hit)} ({100 * hit.mean():.2f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Use regenerated calibration.csv")
    folder = HERE.parent / "results" / "sensor" if parser.parse_args().rerun else HERE
    data = pd.read_csv(folder / "calibration.csv", float_precision="round_trip")
    original, _ = design.select(data)  # Also verifies the full ordered calibration grid.
    indices = np.arange(len(design.CAL))
    full = select(data, indices[None, :]).iloc[0]
    if any(full[arm] != original[arm] for arm in ("G", "C")):
        raise ValueError("Full-sample ranking disagrees with design.py")
    print("Exploratory calibration sensitivity. Locked policies remain unchanged.")
    print("Full calibration:", full.to_dict())
    omitted = np.stack([np.delete(indices, i) for i in indices])
    loo = select(data, omitted)
    print(loo.set_axis(pd.Index(design.CAL, name="omitted_seed")).to_string())
    summarize("Leave one seed out", loo, original)
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, len(indices), size=(N_DRAWS, len(indices)))
    summarize(f"Paired seed bootstrap, RNG seed {RNG_SEED}", select(data, draws), original)


if __name__ == "__main__":
    main()
