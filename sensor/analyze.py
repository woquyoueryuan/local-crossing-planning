"""Audit the held-out sensor experiment and reproduce its paired comparisons.

Run python -B sensor/analyze.py from the release root. Add --rerun to read
the regenerated files and --out DIRECTORY to save all detailed CSV tables.
Binary differences and confidence bounds are fractions, not percentages.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SEEDS = range(487000, 487064)
SCENES = {"S1": "highway_cutin", "S2": "onramp_merge", "S4": "braking_wave"}
SHIFTS = ("shift_behavioral", "shift_multimodal", "shift_sensor")
KEY = ["seed", "scenario", "shift"]
FLAGS = ["near50", "contact50", "goal", "near", "collided", "outside"]
MEANS = ["delivered", "jerk", "lat_jerk", "speed", "steps", "lateral",
         "peak_offset", "progress_ratio", "min_clearance", "min50"]
COUNTERS = ["active", "returned", "samples"]
EXTRA = ["added_near50", "added_contact50", "below_010", "below_025", "below_100"]
ENDPOINTS = FLAGS + EXTRA + MEANS
N_DRAWS = 10_000
RANDOM_SEED = 487064
ATOL = 1e-9


def require(condition, message):
    if not np.all(condition):
        raise ValueError(message)


def validate(frame, tags, source):
    """Check complete, unique evaluation keys before any group calculations."""
    columns = ["tag", *KEY, *FLAGS, *MEANS, *COUNTERS]
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    data = frame[columns].set_index(["tag", *KEY], verify_integrity=True)
    expected = pd.MultiIndex.from_product(
        [tags, SEEDS, SCENES.values(), SHIFTS], names=["tag", *KEY]
    )
    absent = expected.difference(data.index)
    extra = data.index.difference(expected)
    require(len(absent) == len(extra) == 0,
            f"{source}: expected {len(expected)} keys, missing {len(absent)}, extra {len(extra)}")
    data = data.reindex(expected)
    numeric = FLAGS + MEANS + COUNTERS
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    require(np.isfinite(data[numeric].to_numpy(dtype=float)), f"{source}: nonfinite value")
    require(data[FLAGS].isin([0, 1]), f"{source}: nonbinary flag")
    data[FLAGS] = data[FLAGS].astype(int)
    counts = data[["steps", *COUNTERS]]
    require((counts >= 0) & (counts % 1 == 0), f"{source}: invalid count")
    require(data.returned == 0, f"{source}: reserved field returned must be zero")
    require(data.steps.between(1, 160) & ((data.steps == 160) | (data.collided == 1)),
            f"{source}: invalid length or early stop without logged contact")
    require(data[["min_clearance", "min50", "lateral", "peak_offset", "speed",
                  "jerk", "lat_jerk"]] >= 0, f"{source}: negative magnitude")
    require(data.lateral <= data.peak_offset + ATOL, f"{source}: invalid peak offset")
    require(data.min50 <= data.min_clearance + 1e-7, f"{source}: dense grid misses a sample")
    for gap, near, contact in [("min_clearance", "near", "collided"),
                               ("min50", "near50", "contact50")]:
        require(data[near] == (data[gap] < 0.5), f"{source}: inconsistent {near}")
        require(data[contact] == (data[gap] <= 1e-4), f"{source}: inconsistent {contact}")
    require((data.contact50 >= data.collided) & (data.near50 >= data.near),
            f"{source}: dense grid lost a logged event")
    event = (data.collided == 1) | (data.outside == 1)
    expected_d = data.progress_ratio.mask(event, 0.0)
    require(np.isclose(data.delivered, expected_d, rtol=0, atol=ATOL),
            f"{source}: incorrect delivered progress")
    require(data.goal == (~event & (data.progress_ratio >= 0.60) & (data.lateral <= 1.0)),
            f"{source}: incorrect goal flag")
    data["added_near50"] = data.near50 - data.near
    data["added_contact50"] = data.contact50 - data.collided
    for cutoff, label in [(0.10, "below_010"), (0.25, "below_025"), (1.00, "below_100")]:
        data[label] = (data.min50 < cutoff).astype(int)
    return {tag: data.xs(tag, level="tag") for tag in tags}


def panels(index):
    sensor = index.get_level_values("shift") == "shift_sensor"
    yield "sensor", sensor
    yield "overall", np.ones(len(index), dtype=bool)
    for shift in SHIFTS[:2]:
        yield shift, index.get_level_values("shift") == shift
    for short, scene in SCENES.items():
        mask = index.get_level_values("scenario") == scene
        yield f"sensor_{short}", sensor & mask
        yield short, mask


def sign_flip(seed_counts):
    """Inclusive two-sided exact tail over 2**64 whole-seed sign assignments."""
    counts = [int(d) for d in seed_counts]
    observed = abs(sum(counts))
    ways = {0: 1}
    for d in counts:
        update = {}
        for previous, n in ways.items():
            for total in (previous + d, previous - d):
                update[total] = update.get(total, 0) + n
        ways = update
    tail = sum(n for total, n in ways.items() if abs(total) >= observed)
    return tail / (1 << len(counts))


def resampling_counts():
    """Use the same draws for every contrast, endpoint and panel."""
    rng = np.random.default_rng(RANDOM_SEED)
    draws = rng.integers(0, len(SEEDS), size=(N_DRAWS, len(SEEDS)))
    weights = np.zeros((N_DRAWS, len(SEEDS)), dtype=float)
    np.add.at(weights, (np.arange(N_DRAWS)[:, None], draws), 1)
    return weights / len(SEEDS)


def summary(panel, tag, d):
    row = dict(panel=panel, tag=tag, n=len(d))
    row.update({k: int(d[k].sum()) for k in FLAGS + EXTRA + COUNTERS})
    row.update({k: d[k].mean() for k in MEANS})
    return row


def paired(panel, ref, c, other, weights):
    """Binary rates and mean differences use equal weight per paired seed."""
    delta = c[ENDPOINTS] - other[ENDPOINTS]
    grouped = delta.groupby(level="seed", sort=True)
    sizes = grouped.size()
    require(np.array_equal(sizes.index, SEEDS) and sizes.eq(len(c) // len(SEEDS)).all(),
            f"{panel}: unbalanced seed blocks")
    seed_means = grouped.mean().to_numpy(dtype=float)
    draws = np.einsum("bs,sm->bm", weights, seed_means)
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    for j, field in enumerate(ENDPOINTS):
        diffs = delta[field]
        binary = field in FLAGS + EXTRA
        equal = np.abs(diffs) <= ATOL
        row = dict(panel=panel, contrast=f"C-{ref}", endpoint=field, n=len(c),
                   unit="fraction" if binary else "original",
                   C_mean=c[field].mean(), ref_mean=other[field].mean(),
                   delta=diffs.mean(), lo95=low[j], hi95=high[j],
                   equal=int(equal.sum()), C_higher=int((diffs > ATOL).sum()),
                   C_lower=int((diffs < -ATOL).sum()))
        if (panel, ref, field) == ("sensor", "G0", "near50"):
            counts = grouped.sum()[field].to_numpy()
            row["nonzero_seeds"] = int(np.count_nonzero(counts))
            row["p_two_sided"] = sign_flip(counts)
        yield row


def agreement(panel, ref, c, other):
    """Outcome agreement alone does not establish equal commands or trajectories."""
    fields = FLAGS + MEANS
    same = np.isclose(c[fields].to_numpy(dtype=float), other[fields].to_numpy(dtype=float),
                      rtol=0, atol=ATOL).all(axis=1)
    groups = {"same_endpoints": same, "different_endpoints": ~same}
    for label, mask in groups.items():
        for tag, frame in [("C", c), (ref, other)]:
            # These descriptive subsets are defined after observing outcomes.
            subset = frame.loc[mask]
            yield dict(contrast=f"C-{ref}", group=label, **summary(panel, tag, subset))


def gates(paired_table):
    """Apply all predeclared success criteria to C versus G0 only."""
    scores = paired_table[paired_table.contrast == "C-G0"].set_index(["panel", "endpoint"])
    rows = []

    def check(panel, metric, measure, operator, threshold):
        value = scores.at[(panel, metric), measure]
        passed = {"<": value < threshold, ">": value > threshold,
                  "<=": value <= threshold, ">=": value >= threshold}[operator]
        rows.append(dict(panel=panel, endpoint=metric, measure=measure, value=value,
                         operator=operator, threshold=threshold, passed=bool(passed)))

    check("sensor", "near50", "delta", "<", 0.0)
    check("sensor", "near50", "p_two_sided", "<", 0.05)
    for panel in ("sensor", "overall"):
        check(panel, "delivered", "delta", ">=", 0.0)
        check(panel, "goal", "delta", ">=", 0.0)
        check(panel, "near50", "delta", "<=", 0.0)
        check(panel, "contact50", "delta", "<=", 0.0)
        check(panel, "delivered", "lo95", ">", -0.02)
        check(panel, "goal", "lo95", ">", -0.05)
    return pd.DataFrame(rows)


def analyze(references, test):
    """Compute results solely from frozen test drives. No calibration rows are used."""
    old = validate(references, ["G0", "C0"], "references.csv")
    require(references[COUNTERS].eq(0), "Unexpected reference policy diagnostics")
    updated = ["G", "C"] + (["Gmatch"] if "Gmatch" in set(test.tag) else [])
    arms = {**old, **validate(test, updated, "test.csv")}
    weights = resampling_counts()
    summaries, comparisons, profiles = [], [], []
    for panel, mask in panels(arms["C"].index):
        block = {tag: frame.loc[mask] for tag, frame in arms.items()}
        for tag, frame in block.items():
            summaries.append(summary(panel, tag, frame))
            if tag != "C":
                comparisons.extend(paired(panel, tag, block["C"], frame, weights))
                profiles.extend(agreement(panel, tag, block["C"], frame))
    comparisons = pd.DataFrame(comparisons)
    checks = gates(comparisons)
    verdict = pd.DataFrame([dict(contrast="C-G0", primary_pass=checks.passed.iloc[:2].all(),
                                 joint_pass=checks.passed.all(), matched_arm="Gmatch" in arms)])
    return dict(summary=pd.DataFrame(summaries), paired=comparisons,
                agreement=pd.DataFrame(profiles), gates=checks, verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="Read regenerated results/sensor")
    parser.add_argument("--out", type=Path, help="Save summary, paired, agreement, gates and verdict")
    args = parser.parse_args()
    folder = HERE.parent / "results" / "sensor" if args.rerun else HERE
    tables = analyze(*(pd.read_csv(folder / name, float_precision="round_trip")
                       for name in ("references.csv", "test.csv")))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(args.out / f"{name}.csv", index=False)
    for name in ("verdict", "gates", "paired"):
        table = tables[name]
        if name == "paired":
            table = table[table.panel.isin(["sensor", "overall"]) &
                          table.endpoint.isin(["near50", "contact50", "goal", "delivered", "jerk"])]
        print(f"# {name}")
        table.to_csv(sys.stdout, index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
