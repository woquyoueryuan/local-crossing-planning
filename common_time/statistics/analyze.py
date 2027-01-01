"""Analyze the fixed three-arm, 32-seed margin evaluation from one CSV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = range(468000, 468032)
SCENARIOS = ("highway_cutin", "onramp_merge", "braking_wave")
SHIFTS = ("shift_behavioral", "shift_multimodal", "shift_sensor")
METHODS = ("Static", "Dynamic", "Swept")
CONTRASTS = (("Swept", "Static"), ("Dynamic", "Static"), ("Swept", "Dynamic"))
KEY = ["seed", "scenario", "shift"]
FIELDS = ["min_clearance", "near", "collided", "goal", "delivered", "jerk", "min50"]
COUNTERS = ["pairs", "raised", "rescued", "steps_scored", "cost_changed", "zero_to_clear"]
CONTACT = 1e-4
PRIMARY = "N50"
RNG_SEED = 468032
DRAWS = 10_000


def read_evaluation(path):
    """Reject missing pairs, duplicate keys, extra arms and non-evaluation seeds."""
    data = pd.read_csv(path, float_precision="round_trip")
    data = data.set_index(["method", *KEY], verify_integrity=True)
    expected = pd.MultiIndex.from_product(
        [METHODS, SEEDS, SCENARIOS, SHIFTS], names=["method", *KEY]
    )
    missing, extra = expected.difference(data.index), data.index.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(f"Evaluation grid mismatch. Missing {len(missing)} keys, "
                         f"extra {len(extra)}. Examples {list(missing[:2])} {list(extra[:2])}")
    raw = data.reindex(expected)
    for key in ("setting", "onset", "weight"):
        if key in raw and (raw[key].isna().any() or
                           raw[key].groupby(level="method").nunique().ne(1).any()):
            raise ValueError(f"{key} must be fixed within each arm")
    data = raw[FIELDS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("Each endpoint must be finite")
    if not data[["near", "collided", "goal"]].isin([0, 1]).all().all():
        raise ValueError("near, collided and goal must be binary")
    if (data[["min_clearance", "min50", "jerk"]] < 0).any().any():
        raise ValueError("Clearance and RMS jerk must be nonnegative")
    if (data.min50 > data.min_clearance + 1e-9).any():
        raise ValueError("The dense grid must include all 10 Hz samples")
    if (data.near != (data.min_clearance < 0.5)).any():
        raise ValueError("near is inconsistent with the 10 Hz minimum clearance")
    if (data.collided != (data.min_clearance <= CONTACT)).any():
        raise ValueError("collided is inconsistent with the 10 Hz contact rule")
    if "near50" in raw and (raw.near50 != (data.min50 < 0.50)).any():
        raise ValueError("near50 is inconsistent with the 50 Hz minimum clearance")
    if "contact50" in raw and (raw.contact50 != (data.min50 <= CONTACT)).any():
        raise ValueError("contact50 is inconsistent with the 50 Hz contact rule")
    if ((data.collided == 1) & ((data.goal != 0) | (data.delivered != 0))).any():
        raise ValueError("A logged contact requires zero goal and delivered progress")
    arms = {method: data.xs(method, level="method") for method in METHODS}
    return arms, raw


def kernel_summary(raw):
    """Summarize repeated calculations without treating them as independent drives."""
    c = raw.xs("Swept", level="method")[COUNTERS].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(c.to_numpy()).all() or (c < 0).any().any()
            or (c % 1 != 0).any().any() or (c.raised > c.pairs).any()
            or (c.rescued > c.raised).any() or (c.rescued > c.zero_to_clear).any()
            or (c.zero_to_clear > c.pairs).any() or (c.cost_changed > c.steps_scored).any()
            or (c.steps_scored > c.pairs).any()):
        raise ValueError("Inconsistent common-time kernel counters")
    return c.sum().astype("int64").to_frame().T


def endpoints(arm):
    """Keep goal, progress and jerk as logged at the original execution rate."""
    result = pd.DataFrame(index=arm.index)
    for hz, minimum in [(50, arm.min50), (10, arm.min_clearance)]:
        result[f"N{hz}"] = (minimum < 0.5).astype(int)
        result[f"C{hz}"] = (minimum <= CONTACT).astype(int)
        for cutoff in (0.10, 0.25, 1.00):
            result[f"lt{cutoff:.2f}m_{hz}Hz"] = (minimum < cutoff).astype(int)
    result["G"] = arm.goal.astype(int)
    result["D"] = arm.delivered
    result["J"] = arm.jerk
    return result


def exact_sign_flip(seed_counts):
    """Two-sided inclusive tail over every sign assignment to integer seed sums."""
    observed = abs(sum(int(x) for x in seed_counts))
    ways = {0: 1}
    for count in seed_counts:
        update = {}
        for partial, multiplicity in ways.items():
            for total in (partial + int(count), partial - int(count)):
                update[total] = update.get(total, 0) + multiplicity
        ways = update
    tail = sum(n for total, n in ways.items() if abs(total) >= observed)
    return tail / (1 << len(seed_counts))


def estimate(seed_means, sample):
    values = seed_means.to_numpy(dtype=float)
    boot = values[sample].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(estimate=values.mean(), lo95=lo, hi95=hi)


def overall(arms, scores, sample):
    counts = []
    for method, frame in scores.items():
        row = dict(method=method, n=len(frame))
        for name, values in frame.items():
            row[name] = values.mean() if name in ("D", "J") else int(values.sum())
        row["zero50"] = int((arms[method].min50 == 0).sum())
        counts.append(row)

    effects = []
    for first, second in CONTRASTS:
        differences = scores[first] - scores[second]
        for name, delta in differences.items():
            binary = name not in ("D", "J")
            scale = 100 if binary else 1
            clustered = delta.groupby(level="seed", sort=True)
            row = dict(contrast=f"{first}-{second}", endpoint=name,
                       units="pp" if binary else ("m/s^3" if name == "J" else "ratio"),
                       **estimate(clustered.mean() * scale, sample))
            if binary:
                row["first_only"] = int((delta > 0).sum())
                row["second_only"] = int((delta < 0).sum())
            if name == PRIMARY:
                sums = clustered.sum().to_numpy()
                row["p_sign_flip"] = exact_sign_flip(sums)
                row["nonzero_seeds"] = int(np.count_nonzero(sums))
            effects.append(row)
    return pd.DataFrame(counts), pd.DataFrame(effects)


def strata(scores, sample):
    """Compare the 50 Hz primary endpoint within each scenario, shift and cell."""
    hits = pd.DataFrame({name: arm[PRIMARY] for name, arm in scores.items()})
    rows = []
    for levels in [["scenario"], ["shift"], ["scenario", "shift"]]:
        grouping = levels[0] if len(levels) == 1 else levels
        for _, block in hits.groupby(level=grouping, sort=False):
            labels = {key: block.index.get_level_values(key)[0] for key in levels}
            for first, second in CONTRASTS:
                delta = block[first] - block[second]
                per_seed = delta.groupby(level="seed", sort=True).mean()
                rows.append(dict(scenario=labels.get("scenario", "all"),
                                 shift=labels.get("shift", "all"),
                                 contrast=f"{first}-{second}", n=len(block),
                                 first_N50=int(block[first].sum()),
                                 second_N50=int(block[second].sum()),
                                 **estimate(per_seed * 100, sample)))
    return pd.DataFrame(rows)


def agreement(arms, scores):
    """Compare the four-axis and common-time outcomes, without inferring command identity."""
    left, right = arms["Dynamic"], arms["Swept"]
    matches = left.eq(right)
    checks = {name: matches[name] for name in FIELDS}
    for name in ("N50", "C50"):
        checks[name] = scores["Dynamic"][name].eq(scores["Swept"][name])
    checks["all_seven_exact"] = matches.all(axis=1)
    checks["all_seven_atol_1e-9"] = np.isclose(
        left.to_numpy(dtype=float), right.to_numpy(dtype=float), atol=1e-9, rtol=0
    ).all(axis=1)
    return pd.DataFrame([dict(outcome=name, same=int(match.sum()), n=len(match),
                              percent=100 * match.mean()) for name, match in checks.items()])


def analyze(path):
    arms, raw = read_evaluation(path)
    scores = {method: endpoints(arm) for method, arm in arms.items()}
    # Each draw pairs the same 32 seed indices across every method and condition.
    sample = np.random.default_rng(RNG_SEED).integers(0, len(SEEDS), (DRAWS, len(SEEDS)))
    counts, effects = overall(arms, scores, sample)
    tables = {"summary": counts, "contrasts": effects, "strata": strata(scores, sample),
              "agreement": agreement(arms, scores)}
    if set(COUNTERS).issubset(raw.columns):
        tables["kernel"] = kernel_summary(raw)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Full evaluation CSV, excluding calibration")
    parser.add_argument("--out", type=Path, help="Optional directory for CSV tables")
    args = parser.parse_args()
    tables = analyze(args.csv)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    print("32 seeds, 9 starts per seed, 288 per arm. Primary: Swept-Static, N50.")
    print(f"Paired percentile intervals, {DRAWS} draws, seed {RNG_SEED}. "
          "Strata report N50 in percentage points. All intervals and tests unadjusted.")
    for name, table in tables.items():
        print(f"\n{name.upper()}")
        print(table.to_string(index=False, na_rep="", float_format=lambda x: f"{x:.8g}"))
        if args.out:
            table.to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
