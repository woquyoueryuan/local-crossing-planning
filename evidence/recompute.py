"""Recompute paired summaries from fixed synthetic drive endpoints. Requires NumPy."""
from __future__ import annotations

import csv
import hashlib
import os
from functools import lru_cache
from itertools import product
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SCENES = ("highway_cutin", "onramp_merge", "intersection_cross", "braking_wave")
NONCROSS = SCENES[:2] + SCENES[3:]
SHIFTS = ("shift_behavioral", "shift_multimodal", "shift_sensor")
FLAGS = {"collided", "near", "goal", "lateral_only", "contact50", "near50", "below_1m"}
DRAWS = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(filename):
    manifest = (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    checksums = {name: digest for digest, name in (line.split() for line in manifest)}
    path = HERE / filename
    data = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(data).hexdigest() == checksums[filename], f"Changed file {filename}")
    return list(csv.DictReader(data.decode("ascii").splitlines()))


def arrange(rows, seeds, axes, arms):
    """Build matched seed-by-condition matrices and check the entire factorial design."""
    keys = ["seed", *axes, "method"]
    records = {tuple(r[k] for k in keys): r for r in rows}
    starts = list(product(map(str, seeds), *axes.values()))
    expected = {(*start, arm) for start in starts for arm in arms}
    require(len(records) == len(rows) and records.keys() == expected, "Incomplete or duplicate cells")
    matrices = {}
    for arm in arms:
        aligned = [records[(*start, arm)] for start in starts]
        x = {}
        for field in aligned[0]:
            if field in keys or field == "panel":
                continue
            if field == "min50" and arm == "Slot" and "scenario" in axes:
                require(all(r[field] == "" for r in aligned), "Unexpected 50 Hz Slot value")
                continue
            values = np.array([float(r[field]) for r in aligned]).reshape(len(seeds), -1)
            require(np.isfinite(values).all(), f"Invalid {field}")
            x[field] = values
        gap = x["min_clearance"]
        require((gap >= 0).all(), "Negative clearance")
        for field, flag in [("near", gap < 0.5), ("collided", gap <= 1e-4), ("below_1m", gap < 1)]:
            if field in x:
                np.testing.assert_array_equal(flag, x[field])
            x[field] = flag.astype(float)
        if "min50" in x:
            dense = x["min50"]
            require(((dense >= 0) & (dense <= gap + 1e-9)).all(), "Inconsistent dense minimum")
            x["contact50"] = (dense <= 1e-4).astype(float)
            x["near50"] = (dense < 0.5).astype(float)
        if "pass_time" in x:
            t = x["pass_time"]
            require(((t > 0) & (t <= 16) & ((x["collided"] == 0) | (t == 16))).all(),
                    "Invalid crossing penalty")
            x["time50"] = np.where(x["contact50"], 16.0, t)
        if "delivered" in x:
            require((x["delivered"][x["collided"] == 1] == 0).all(), "Contact with progress")
        if "terminal_error" in x:
            eligible = x["delivered"] >= 0.6
            np.testing.assert_array_equal(x["goal"], eligible & (x["terminal_error"] <= 1))
            np.testing.assert_array_equal(x["lateral_only"], eligible & (x["terminal_error"] > 1))
        matrices[arm] = x
    return matrices


@lru_cache(maxsize=None)
def weights(seed, n):
    """Preserve each study's random stream while resampling n entire seeds per draw."""
    rng = np.random.default_rng(seed)
    if seed in (289591, 27037):
        return rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    sampled = rng.integers(0, n, size=(DRAWS, n))
    counts = np.zeros_like(sampled)
    np.add.at(counts, (np.arange(DRAWS)[:, None], sampled), 1)
    return counts


def contrast(label, data, left, right, metrics, seed, subset=slice(None)):
    """Compute differences before resampling. Every seed has the same number of starts."""
    metrics = metrics.split()
    a, b = [np.stack([data[m][k][:, subset] for k in metrics], axis=-1) for m in (left, right)]
    n, width, _ = a.shape
    diff = a - b
    boots = weights(seed, n) @ diff.sum(axis=1) / (n * width)
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
    print(f"\n{label}   {left} minus {right}   {n * width} starts, {n} seeds, RNG {seed}")
    print(f"{'endpoint':<19} {'left':>9} {'right':>9}    {'delta':>10}    {'95% interval':>21}")
    results = {}
    for j, metric in enumerate(metrics):
        if metric in FLAGS:
            summaries = [int(v[..., j].sum()) for v in (a, b)]
            values = f"{summaries[0]:9d} {summaries[1]:9d}"
            scale, unit = 100, " pp"
        else:
            summaries = [v[..., j].mean() for v in (a, b)]
            values = f"{summaries[0]:9.5f} {summaries[1]:9.5f}"
            scale, unit = 1, ""
        stats = np.array([diff[..., j].mean(), lo[j], hi[j]]) * scale
        delta, low, high = stats
        print(f"{metric:<19} {values}    {delta:+10.5f}  [{low:+10.5f}, {high:+10.5f}]{unit}")
        results[metric] = np.r_[summaries, stats]
    return results


def check(result, metric, expected):
    """Regression checks use rounded independent targets after all calculations."""
    np.testing.assert_allclose(result[metric], expected, atol=5.01e-6, rtol=0, err_msg=metric)


def crossings():
    rows = read("crossings.csv")
    require(len(rows) == 432, "Expected 432 crossing drives")
    screened = ("nominal", "shift_sensor")
    for panel, label, seeds, noise in [
        ("urban", "Reactive", range(95000, 95024), screened),
        ("passive", "Passive", range(95000, 95024), screened),
        ("layout", "Layout", range(94000, 94016), SHIFTS),
    ]:
        data = arrange([r for r in rows if r["panel"] == panel], seeds, {"shift": noise},
                       ("Slot", "FullWidth", "NoSweep"))
        for other in ("FullWidth", "NoSweep"):
            primary = contrast(label, data, "Slot", other, "pass_time collided near", 289591)
            audit = contrast(label + " grid audit", data, "Slot", other,
                             "pass_time time50 contact50 near50", 13779)
            if other == "FullWidth":
                check(primary, "pass_time", {
                    "urban": (6.03125, 8.31042, -2.27917, -3.42714, -1.25833),
                    "passive": (6.18750, 9.15833, -2.97083, -4.00417, -1.95828),
                    "layout": (6.47083, 7.71667, -1.24583, -2.06042, -0.43536),
                }[panel])
                np.testing.assert_array_equal(audit["pass_time"], audit["time50"])
            elif panel == "layout":
                check(audit, "contact50", (2, 6, -8.33333, -25, 4.16667))
                check(audit, "time50", (6.47083, 6.78333, -0.31250, -1.97505, 1.14380))
            else:
                check(primary, "near", (3, 4, -2.08333, -12.5, 6.25) if panel == "urban"
                      else (1, 6, -10.41667, -22.91667, 0))


def shift():
    rows = read("shift.csv")
    require(len(rows) == 864, "Expected 864 Shift drives")
    axes = {"scenario": SCENES, "shift": SHIFTS}
    noncross = [s in NONCROSS for s, _ in product(*axes.values())]
    for i, (panel, start) in enumerate([("r4_main", 93000), ("fresh_shift", 96000)]):
        label = f"Shift {i + 1}"
        data = arrange([r for r in rows if r["panel"] == panel], range(start, start + 12),
                       axes, ("Slot", "EnvelopeStatic", "Envelope"))
        require(data["Slot"]["near"].sum() == 89, "Unexpected Slot count")
        print(f"\n{label} Slot near count {int(data['Slot']['near'].sum())} / 144")
        args = (data, "Envelope", "EnvelopeStatic")
        main = contrast(label, *args, "near collided below_1m goal delivered jerk", 42)
        sub = contrast(label + " excluding S3", *args, "near", 20270102, noncross)
        audit = contrast(label + " grid audit", *args, "near50 contact50", 13778)
        check(main, "near", [(36, 45, -6.25, -9.73958, -2.08333),
                             (47, 55, -5.55556, -9.72222, -1.38889)][i])
        check(sub, "near", [(33, 41, -7.40741, -12.03704, -2.77778),
                            (42, 50, -7.40741, -12.96296, -1.85185)][i])
        check(audit, "near50", [(39, 50, -7.63889, -11.80556, -4.16667),
                                (49, 59, -6.94444, -11.80556, -2.08333)][i])
        diff = (data["Envelope"]["near"] - data["EnvelopeStatic"]["near"]).sum(axis=1)
        signs = np.array(list(product((-1, 1), repeat=len(diff))))
        p = (np.abs(signs @ diff) >= abs(diff.sum())).mean()
        print(f"{label} whole-seed sign-flip p = {p:.7f}")
        require(p == (0.03125, 0.0546875)[i], "Sign-flip check failed")


def recovery():
    axes = {"scenario": NONCROSS, "shift": SHIFTS}
    data = arrange(read("recovery.csv"), range(274100, 274124), axes,
                   ("EnvelopeStatic", "Envelope", "Terminal12"))
    fields = "near collided goal lateral_only delivered terminal_error jerk"
    margin = contrast("Follow-up", data, "Envelope", "EnvelopeStatic", fields, 13777)
    terminal = contrast("Follow-up", data, "Terminal12", "Envelope", fields, 13777)
    check(margin, "near", (67, 82, -6.94444, -9.72222, -4.16667))
    check(terminal, "goal", (182, 146, 16.66667, 9.25926, 25))
    check(terminal, "collided", (7, 3, 1.85185, -0.46296, 4.62963))
    check(terminal, "delivered", (0.84165, 0.89961, -0.05796, -0.08076, -0.03703))
    for metric in ("goal", "collided"):
        delta = data["Terminal12"][metric] - data["Envelope"][metric]
        print(f"Terminal12 minus Envelope {metric} counts in S1, S2, S4",
              delta.reshape(24, 3, 3).sum(axis=(0, 2)).astype(int).tolist())


def pressure():
    axes = {"lanes": ("1", "2"), "braking": ("0", "1")}
    data = arrange(read("pressure.csv"), range(281000, 281064), axes, ("Slot", "NoRear"))
    for x in data.values():
        np.testing.assert_array_equal(x["initial_front_m"] < 0.5, x["near"])
        require((x["initial_rear_m"] >= 0.5).all(), "Unexpected near follower")
        require((x["brake_full_mps"] >= x["brake_mps"] - 1e-10).all(), "Invalid braking sum")
    args = (data, "Slot", "NoRear")
    fields = "initial_rear_m initial_front_m collided near below_1m jerk brake_mps brake_full_mps"
    all_pairs = contrast("Pressure", *args, fields, 27037)
    check(all_pairs, "initial_rear_m", (7.80587, 7.75716, 0.04872, 0.02897, 0.06946))
    check(all_pairs, "initial_front_m", (2.44424, 2.54466, -0.10042, -0.18737, -0.02776))
    check(all_pairs, "near", (59, 85, -10.15625, -14.06250, -6.64063))
    check(all_pairs, "below_1m", (109, 107, 0.78125, -0.78125, 2.34375))
    check(all_pairs, "brake_full_mps", (10.36005, 10.37480, -0.01475, -0.04293, 0.01536))
    for lane in ("1", "2"):
        keep = [width == lane for width, _ in product(*axes.values())]
        contrast(f"Pressure, lanes = {lane}", *args, "initial_rear_m", 27037, keep)
    braking = contrast("Pressure, two lanes and braking", *args, "near", 27037, [3])
    np.testing.assert_array_equal(braking["near"][:2], [28, 51])


if __name__ == "__main__":
    print("Binary endpoints show counts and percentage-point differences (pp).")
    print("Other endpoints show means and mean differences in the original units.")
    crossings()
    shift()
    recovery()
    pressure()
    print("\nPASS   Four checksums, 2456 synthetic drives, matched schedules and reference contrasts.")
