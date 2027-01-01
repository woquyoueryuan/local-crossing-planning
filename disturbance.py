"""Post hoc disturbance analysis for matched non-crossing simulations.

Run python -B disturbance.py from the extracted package. Only the two local
evidence tables are needed. Rates are differences in percentage points,
Envelope minus EnvelopeStatic. Intervals are marginal, with no adjustment
for multiple comparisons. No simulation is launched and no file is written.
"""
from pathlib import Path

import numpy as np
import pandas as pd


EVIDENCE = Path(__file__).resolve().parent / "evidence"
SEEDS = {
    "r4_main": range(93000, 93012),
    "fresh_shift": range(96000, 96012),
    "followup": range(274100, 274124),
}
SCENARIOS = ["highway_cutin", "onramp_merge", "braking_wave"]
SHIFTS = ["shift_behavioral", "shift_multimodal", "shift_sensor"]
METHODS = ["EnvelopeStatic", "Envelope"]
KEY = ["panel", "seed", "scenario", "shift"]
N_DRAWS = 10_000
RNG_SEED = 20270101


def matched_drives(shift, recovery):
    """Keep S1/S2/S4. Exclude repeated Shift 2 trajectories from recovery."""
    followup = recovery.loc[recovery.seed.isin(SEEDS["followup"])].assign(panel="followup")
    drives = pd.concat([shift, followup], ignore_index=True)
    drives = drives.loc[drives.method.isin(METHODS) & drives.scenario.isin(SCENARIOS)]
    drives = drives.set_index(KEY + ["method"], verify_integrity=True).sort_index()
    expected = pd.MultiIndex.from_tuples(
        [(panel, seed, scenario, disturbance, method)
         for panel, seeds in SEEDS.items() for seed in seeds
         for scenario in SCENARIOS for disturbance in SHIFTS for method in METHODS],
        names=KEY + ["method"],
    ).sort_values()
    pd.testing.assert_index_equal(drives.index, expected)
    if not np.isfinite(drives.min_clearance).all() or (drives.min_clearance < 0).any():
        raise ValueError("Invalid 10 Hz minimum clearance")
    np.testing.assert_array_equal(drives.near, (drives.min_clearance < 0.50).astype(int))
    np.testing.assert_array_equal(drives.collided, (drives.min_clearance <= 1e-4).astype(int))

    # Only the first two cohorts underwent the nominal 50 Hz rescan.
    scanned = drives.loc[drives.index.get_level_values("panel") != "followup"]
    if (not np.isfinite(scanned.min50).all() or (scanned.min50 < 0).any()
            or (scanned.min50 > scanned.min_clearance + 1e-9).any()):
        raise ValueError("Invalid 50 Hz minimum clearance")
    return (drives.min_clearance.unstack("method")[METHODS],
            scanned.min50.unstack("method")[METHODS])


def paired_intervals(hits):
    """Resample each cohort's seeds jointly across all three disturbances."""
    delta = hits.Envelope - hits.EnvelopeStatic
    cells = delta.groupby(level=["panel", "seed", "shift"]).mean().unstack("shift")[SHIFTS]
    rng = np.random.default_rng(RNG_SEED)
    draws = np.zeros((N_DRAWS, len(SHIFTS)))
    # Alphabetical cohort order and ascending seed order fix the random draws.
    for _, group in cells.sort_index().groupby(level="panel", sort=True):
        n = len(group)
        sample = rng.integers(0, n, size=(N_DRAWS, n))
        draws += group.to_numpy()[sample].sum(axis=1)
    draws /= len(cells)
    estimate = cells.mean().to_numpy()
    # Compare A with the average of B and C within the same paired draws.
    statistic = np.r_[estimate, estimate[0] - estimate[1:].mean()]
    draws = np.column_stack([draws, draws[:, 0] - draws[:, 1:].mean(axis=1)])
    limits = np.quantile(draws, [0.025, 0.975], axis=0)
    return 100 * np.column_stack([statistic, limits.T])


def report(shift, recovery):
    original, dense = matched_drives(shift, recovery)
    np.testing.assert_equal((len(original), len(dense)), (432, 216))
    print("Exploratory comparisons on S1, S2, S4. Counts are static then dynamic.")
    print("A = behavioral, B = multimodal, C = sensor.")
    print(f"10 Hz: {len(original)} pairs, 48 seeds. 50 Hz: {len(dense)} pairs, 24 seeds.")
    hits = (original < 0.50).astype(int)
    by_cohort = hits.groupby(level=["panel", "shift"]).sum()
    print("10 Hz, clearance < 0.50 m, by cohort and disturbance")
    for panel, seeds in SEEDS.items():
        block = by_cohort.loc[panel].loc[SHIFTS]
        print(f"{panel:12} n={len(seeds)*3} each  " + "  ".join(
            f"{label} {s}/{d}" for label, (s, d) in zip("ABC", block.to_numpy())))
    np.testing.assert_array_equal(
        by_cohort.xs(SHIFTS[0], level="shift").loc[list(SEEDS)],
        [[15, 9], [20, 11], [30, 17]],
    )

    counts = hits.groupby(level="shift").sum().loc[SHIFTS]
    np.testing.assert_array_equal(counts, [[65, 37], [51, 49], [57, 56]])
    net = counts.EnvelopeStatic - counts.Envelope
    print(f"A contributes {net.iloc[0]} of {net.sum()} fewer near encounters.")
    stats = paired_intervals(hits)
    np.testing.assert_allclose(stats, [
        [-19.44, -25.69, -13.19], [-1.39, -3.47, 0.00],
        [-0.69, -2.78, 1.39], [-18.40, -25.00, -11.81],
    ], atol=0.005, rtol=0)
    print(f"10 Hz paired changes in pp, 95% intervals ({N_DRAWS} draws, seed {RNG_SEED})")
    for label, (s, d), (mean, low, high) in zip("ABC", counts.to_numpy(), stats):
        print(f"{label} {s}/{d} of 144: {mean:+.2f} [{low:.2f}, {high:.2f}]")
    mean, low, high = stats[-1]
    print(f"A minus mean(B, C): {mean:+.2f} [{low:.2f}, {high:.2f}]")

    for threshold, expected in [(0.25, [34, 32]), (0.10, [17, 17])]:
        totals = (original < threshold).sum()
        np.testing.assert_array_equal(totals, expected)
        print(f"10 Hz < {threshold:.2f} m: {totals.iloc[0]}/{totals.iloc[1]} of 432")
    rescored = (dense < 0.50).groupby(level="shift").sum().loc[SHIFTS]
    np.testing.assert_array_equal(rescored, [[40, 24], [25, 24], [32, 32]])
    print("50 Hz < 0.50 m, Shift 1 and 2 only (72 pairs per disturbance)")
    for label, (s, d) in zip("ABC", rescored.to_numpy()):
        print(f"{label} {s}/{d}")


if __name__ == "__main__":
    report(pd.read_csv(EVIDENCE / "shift.csv", float_precision="round_trip"),
           pd.read_csv(EVIDENCE / "recovery.csv", float_precision="round_trip"))
