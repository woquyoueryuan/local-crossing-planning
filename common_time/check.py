"""Audit the common-time study tables without loading the planner or the simulator.

By default, read the archive beside this script. With --rerun, also audit the
regenerated tables and compare all rows with the archive. No files are written.
"""

import argparse
import json
from itertools import chain, product
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "common_time"
METHODS = ("Static", "Dynamic", "Swept")
SCENARIOS = ("highway_cutin", "onramp_merge", "braking_wave")
SHIFTS = ("shift_behavioral", "shift_multimodal", "shift_sensor")
SCREENED = ("nominal", "shift_sensor")
GRID = tuple(product((0.90, 1.20, 1.50), (125, 250)))
TRIAL = ["method", "setting", "seed", "scenario", "shift"]
COMMAND = ["panel", "seed", "scenario", "shift"]
CROSSING = ["panel", "seed", "shift", "method"]
METRICS = ["min_clearance", "collided", "near", "goal", "delivered", "jerk"]
DENSE = ["min50", "near50", "contact50", "outside", "steps"]
KERNEL = ["pairs", "raised", "rescued", "steps_scored", "cost_changed", "zero_to_clear"]
TICKS = [
    "ticks", "multiple", "cert_cmd", "cert_candidate", "multiple_cert_cmd",
    "different_static", "different_dynamic", "index_static", "index_dynamic",
    "violations", "multiple_cert_candidate", "width", "multiple_width",
    "width_cert_cmd", "width_cert_candidate",
]
CONTINUOUS = {"min_clearance", "min50", "jerk", "delivered", "reconstruction_error",
              "pass_time", "D", "J", "loss"}


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def read(folder, name, key, expected, fields):
    """Check the full schedule, including order used by the simulation runners."""
    path = folder / f"{name}.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    require(set(frame.columns) == set(key + fields), f"{path}: unexpected columns")
    observed = list(frame[key].itertuples(index=False, name=None))
    schedule = list(expected)
    require(len(observed) == len(schedule), f"{path}: expected {len(schedule)} rows")
    require(not frame.duplicated(key).any(), f"{path}: duplicate trial keys")
    for i, (actual, wanted) in enumerate(zip(observed, schedule), start=2):
        require(actual == wanted, f"{path}: row {i} has key {actual}, expected {wanted}")
    require(np.isfinite(frame[fields].to_numpy(dtype=float)), f"{path}: nonfinite data")
    return frame


def check_outcomes(d, name, dense=True):
    require(d[["near", "collided", "goal"]].isin([0, 1]), f"{name}: nonbinary indicator")
    require((d.min_clearance >= 0) & (d.jerk >= 0), f"{name}: negative distance or RMS jerk")
    require(d.near == (d.min_clearance < 0.5), f"{name}: inconsistent 10 Hz near flag")
    require(d.collided == (d.min_clearance <= 1e-4), f"{name}: inconsistent 10 Hz contact")
    length = d.steps if dense else d.ticks
    require(length.between(1, 160) & (length % 1 == 0), f"{name}: invalid duration")
    require((length == 160) | (d.collided == 1), f"{name}: unexplained early stop")
    event = d.collided == 1
    if dense:
        require(d.outside.isin([0, 1]), f"{name}: invalid exit flag")
        event = event | (d.outside == 1)
        require((d.min50 >= 0) & (d.min50 <= d.min_clearance + 1e-7),
                f"{name}: dense grid misses a 10 Hz sample")
        require(d.contact50 == (d.min50 <= 1e-4), f"{name}: inconsistent 50 Hz contact")
        require(d.near50 == (d.min50 < 0.5), f"{name}: inconsistent 50 Hz near flag")
        require((d.near50 >= d.near) & (d.contact50 >= d.collided),
                f"{name}: dense grid lost a 10 Hz event")
    require((~event) | ((d.delivered == 0) & (d.goal == 0)), f"{name}: event credited")
    require((d.goal == 0) | (d.delivered >= 0.60), f"{name}: goal below progress floor")


def check_kernel(d, name):
    require((d[KERNEL] >= 0) & (d[KERNEL] % 1 == 0), f"{name}: invalid kernel counts")
    require((d.raised <= d.pairs) & (d.rescued <= d.raised)
            & (d.rescued <= d.zero_to_clear) & (d.zero_to_clear <= d.pairs)
            & (d.cost_changed <= d.steps_scored) & (d.steps_scored <= d.pairs),
            f"{name}: inconsistent kernel counts")


def check_panel(folder, name, seeds, policies):
    schedule = ((m, k, s, x, h) for s, x, h in product(seeds, SCENARIOS, SHIFTS)
                for m, k in policies)
    d = read(folder, name, TRIAL, schedule,
             METRICS + DENSE + KERNEL + ["onset", "weight", "reconstruction_error"])
    settings = np.asarray(GRID)[d.setting.to_numpy(dtype=int)]
    require(d[["onset", "weight"]].to_numpy() == settings, f"{name}: grid mismatch")
    require((d.reconstruction_error >= 0) & (d.reconstruction_error < 1e-7),
            f"{name}: 10 Hz reconstruction failed")
    check_outcomes(d, name)
    check_kernel(d, name)
    require(d.loc[d.method != "Swept", KERNEL] == 0, f"{name}: unexpected kernel counts")
    return d


def check_selection(folder, calibration):
    """Reconstruct the floor shortfall and all tie-breaks from individual drives."""
    fields = ["onset", "weight", "n", "C", "N", "G", "D", "J", "loss"]
    saved = read(folder, "selection", ["method", "setting"],
                 product(sorted(METHODS), range(len(GRID))), fields)
    chosen = {}
    for method in METHODS:
        ranks = []
        for k, (onset, weight) in enumerate(GRID):
            rows = calibration[(calibration.method == method) & (calibration.setting == k)]
            n = len(rows)
            require(n == 90, "Each calibration policy needs 90 drives")
            c, near, g = rows.contact50.sum(), rows.near50.sum(), rows.goal.sum()
            progress, jerk = rows.delivered.mean(), rows.jerk.mean()
            loss = max(0, 0.89 - progress) + max(0, 0.60 - g / n)
            stats = [onset, weight, n, c, near, g, progress, jerk, loss]
            stored = saved[(saved.method == method) & (saved.setting == k)]
            np.testing.assert_allclose(stored[fields].to_numpy()[0], stats, rtol=0, atol=1e-12,
                                       err_msg=f"selection.csv: {method}, setting {k}")
            ranks.append((loss, c, near, -progress, jerk, k))
        best = min(ranks)
        chosen[method] = best[-1]
        print(f"  {method}: setting {best[-1]}, total floor shortfall {best[0]:.8f}")
    recorded = json.loads((folder / "choice.json").read_text(encoding="utf-8"))
    require(recorded == chosen, f"choice.json: recomputed {chosen}, found {recorded}")
    return chosen, saved


def check_commands(folder):
    scene = ["intersection_cross"]
    jobs = chain(product(["reactive", "passive"], range(95000, 95024), scene, SCREENED),
                 product(["layout"], range(94000, 94016), scene, SHIFTS),
                 product(["noncross"], range(395800, 395824), SCENARIOS, SHIFTS))
    d = read(folder, "commands", COMMAND, jobs, TICKS + KERNEL + METRICS)
    check_outcomes(d, "commands", dense=False)
    check_kernel(d, "commands")
    require((d[TICKS] >= 0) & (d[TICKS] % 1 == 0) & d[TICKS].le(d.ticks, axis=0),
            "commands: invalid tick counts")
    require(d.violations == 0, "commands: violated ranking checks")
    require((d.cert_candidate <= d.cert_cmd)
            & (d.cert_cmd - d.multiple_cert_cmd == d.ticks - d.multiple)
            & (d.multiple_cert_candidate <= d.multiple_cert_cmd)
            & (d.multiple_cert_candidate <= d.cert_candidate)
            & (d.multiple_cert_cmd <= d.multiple), "commands: inconsistent certificates")
    require((d.multiple_width <= d.multiple) & (d.multiple_width <= d.width)
            & (d.width_cert_cmd <= d.multiple_width)
            & (d.width_cert_cmd <= d.multiple_cert_cmd)
            & (d.width_cert_candidate <= d.width_cert_cmd)
            & (d.width_cert_candidate <= d.multiple_cert_candidate),
            "commands: inconsistent width counts")
    for ref in ["static", "dynamic"]:
        changed, index = d[f"different_{ref}"], d[f"index_{ref}"]
        require((changed <= index) & (changed + d.cert_cmd <= d.ticks)
                & (index + d.cert_candidate <= d.ticks), f"commands: {ref} disagreement")
    return d


def check_crossing(folder):
    jobs = chain(product(["reactive", "passive"], range(469000, 469024), SCREENED, METHODS),
                 product(["layout"], range(469100, 469116), SHIFTS, METHODS))
    d = read(folder, "crossing", CROSSING, jobs, METRICS + DENSE + ["pass_time", "pass_ok"])
    check_outcomes(d, "crossing")
    require(d.pass_ok.isin([0, 1]) & d.pass_time.between(0.1, 16), "crossing: bad passage")
    require(np.isclose(10 * d.pass_time, np.rint(10 * d.pass_time), atol=1e-8, rtol=0),
            "crossing: passage time off the 10 Hz grid")
    require((d.pass_ok == 1) | (d.pass_time == 16), "crossing: missing failure penalty")
    require((d.pass_ok == 0) | ((d.collided == 0) & (d.outside == 0)),
            "crossing: successful passage with a 10 Hz event")
    return d


def audit(folder):
    tables = {}
    policies = list(product(METHODS, range(len(GRID))))
    tables["calibration"] = check_panel(folder, "calibration", range(467000, 467010), policies)
    chosen, tables["selection"] = check_selection(folder, tables["calibration"])
    seeds = range(468000, 468032)
    tables["eval"] = check_panel(folder, "eval", seeds, list(chosen.items()))
    tables["matched"] = check_panel(folder, "matched", seeds, [("Dynamic", chosen["Swept"])])
    tables["commands"] = check_commands(folder)
    tables["crossing"] = check_crossing(folder)
    for name, frame in tables.items():
        print(f"  {name}.csv: {len(frame)} rows verified")
    return tables


def compare(archive, regenerated):
    """Require exact keys, settings, counts and flags, allowing small numerical drift."""
    for name, reference in archive.items():
        current = regenerated[name]
        for field in reference:
            message = f"{name}.csv: {field} differs from the archive"
            if field in CONTINUOUS:
                np.testing.assert_allclose(current[field], reference[field],
                                           rtol=1e-7, atol=1e-7, err_msg=message)
            else:
                np.testing.assert_array_equal(current[field], reference[field], err_msg=message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Also check results/common_time")
    args = parser.parse_args()
    print("Checking the archived common-time study")
    archive = audit(HERE)
    if args.rerun:
        print("Checking regenerated results")
        compare(archive, audit(RESULTS))
        print("All regenerated rows match the archive within tolerance.")


if __name__ == "__main__":
    main()
