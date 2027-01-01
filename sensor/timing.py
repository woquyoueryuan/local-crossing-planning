"""Serial decision timing on six shared sensor-shift starts.

Run python -B sensor/timing.py to summarize archived per-decision times.
Use --rerun to benchmark G0, G and C and write results/sensor/timing.csv.
The order rotates across starts. Each policy executes its own closed-loop
drive through the first logged contact or the 160-step horizon.

Wall-clock milliseconds span feedback processing, prediction, calibration,
observation preparation and planning. The planning subset includes the
policy's own observation filter. Compilation, model loading, initialization,
simulator steps and retrospective scoring lie outside the measured interval.
All executed decisions, including the first of each drive, enter the pooled
quantiles. Host load affects the results. This is no worst-case time bound.
"""

import argparse
from itertools import product
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "sensor"
ARMS = ("G0", "G", "C")
SHIFT = "shift_sensor"
SCENES = ("highway_cutin", "onramp_merge", "braking_wave")
STARTS = tuple(product(SCENES, (487000, 487001)))


def schedule():
    for drive, (scene, seed) in enumerate(STARTS):
        k = drive % len(ARMS)
        for position, method in enumerate(ARMS[k:] + ARMS[:k]):
            yield drive, position, method, scene, seed


def benchmark():
    import sys
    sys.path.insert(0,str(HERE))
    import simulate as sim
    import design

    sim.prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    source = OUT if (OUT / "selection.json").is_file() else HERE
    choices, _ = design.lock(source)
    configs = {"G0": "G0", "G": choices["G"], "C": choices["C"]}
    print("Locked configurations:", configs)
    sim.LIBS = {tag: sim.compile_arm(tag) for tag in configs.values()}
    sim.init()
    rows = []
    try:
        for drive, position, method, scene, seed in schedule():
            tag = configs[method]
            sim.rev.Planner4Rev = sim.BASE if tag in sim.OLD else sim.MODEL
            frames = []
            record = sim.rev.run_episode(
                sim.rev._G_NET, sim.rev._G_REFS, "Envelope", scene, SHIFT, seed,
                None, None, sim.Capture, sim.LIBS[tag], timing_log=frames,
            )
            if len(frames) != record["steps"]:
                raise ValueError("The timing log does not cover every executed decision")
            for tick, total, plan, _ in frames:
                rows.append(dict(method=method, config=tag, drive=drive, position=position,
                                 scenario=scene, seed=seed, shift=SHIFT, tick=tick,
                                 steps=record["steps"], ms=total, planning=plan))
    finally:
        sim.rev.Planner4Rev = sim.BASE
    return pd.DataFrame(rows)


def summarize(data):
    keys = ["drive", "position", "method", "scenario", "seed"]
    if list(data[keys].drop_duplicates().itertuples(index=False, name=None)) != list(schedule()):
        raise ValueError("Expected six sensor starts with three policies in cyclic order")
    if not data["shift"].eq(SHIFT).all() or data.isna().any().any():
        raise ValueError("Missing timing fields or unexpected disturbance")
    if (not np.isfinite(data[["ms", "planning"]].to_numpy()).all()
            or not ((data.ms >= data.planning) & (data.planning > 0)).all()):
        raise ValueError("Invalid decision times")
    if not data.groupby("method").config.nunique().eq(1).all():
        raise ValueError("Each policy must use one fixed configuration")
    for _, group in data.groupby(keys, sort=False):
        if (not 1 <= len(group) <= 160 or not group.steps.eq(len(group)).all()
                or not np.array_equal(group.tick, np.arange(len(group)))):
            raise ValueError("Incomplete or duplicated decision log")
    stats = []
    for method in ARMS:
        arm = data[data.method == method]
        stats.append(dict(method=method, drives=arm.drive.nunique(), decisions=len(arm),
                          mean_ms=arm.ms.mean(), median_ms=arm.ms.median(),
                          p95_ms=arm.ms.quantile(.95), p99_ms=arm.ms.quantile(.99),
                          max_ms=arm.ms.max(), over_100_ms=int((arm.ms > 100).sum()),
                          plan_median_ms=arm.planning.median()))
    return pd.DataFrame(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Execute all 18 drives serially")
    args = parser.parse_args()
    data = benchmark() if args.rerun else pd.read_csv(HERE / "timing.csv", float_precision="round_trip")
    summary = summarize(data)
    if args.rerun:
        temporary = OUT / "timing.csv.tmp"
        data.to_csv(temporary, index=False)
        temporary.replace(OUT / "timing.csv")
    print("One CPU thread, pooled wall-clock times including the first decision of each drive.")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
