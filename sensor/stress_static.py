"""Post hoc static controls added after the original stress results were available.

Reuse the frozen calibration and all 144 stress starts without a new selection.
G is the independently selected updated static policy. Gmatch uses the same
clearance onset, tracking and service terms as C, replacing only the margin.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import sys
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import time
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stress
from stress import np, pd, design, SCENES, CASES, SEEDS, KEYS

OUT = HERE.parent / 'results' / 'sensor'
ARMS = ('G', 'Gmatch')
OUTCOMES = ['near50', 'contact50', 'goal', 'delivered', 'jerk']


def worker():
    global BASE_ENV
    sim.init()
    BASE_ENV = sim.Capture


def pair(job):
    seed, scene, case = job
    rows, first = [], None
    for arm in ARMS:
        sim.Capture = stress.environment(BASE_ENV, case)
        row = sim.run_one((seed, scene, 'shift_sensor', CHOICES[arm]))
        assert row.pop('shift') == 'shift_sensor'
        row.update(condition=case, tag=arm, policy=CHOICES[arm])
        rows.append(row)
        stream = sim.Capture.instance.streams
        if first is not None:
            assert all(a == b for a, b in zip(first, stream))
        first = stream
    return rows


def validate(df, choices):
    expected = list(product(SEEDS, SCENES, CASES, ARMS))
    assert list(df[KEYS].itertuples(index=False, name=None)) == expected
    assert not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all()
    assert (df.policy == df.tag.map(choices)).all()
    assert (df.steps.between(1, 160) & (df.steps % 1 == 0)).all()
    assert ((df.steps == 160) | (df.collided == 1)).all()
    assert (df.samples == df.steps).all() and df.active.between(0, df.samples).all()
    assert df.min50.between(0, df.min_clearance + 1e-8).all()
    for field, near, hit in [('min50', 'near50', 'contact50'),
                              ('min_clearance', 'near', 'collided')]:
        assert (df[near] == (df[field] < .5)).all()
        assert (df[hit] == (df[field] <= 1e-4)).all()
    event = (df.collided == 1) | (df.outside == 1)
    np.testing.assert_allclose(df.delivered, np.where(event, 0., df.progress_ratio),
                               atol=1e-10, rtol=0.)
    assert (df.goal == ((df.delivered >= .6) & (df.lateral <= 1.))).all()
    return df


def report(df, first):
    c = first[first.tag == 'C'].set_index(KEYS[:3]).sort_index()
    sample = np.random.default_rng(488016).integers(0, len(SEEDS), (10000, len(SEEDS)))
    print('Post hoc static controls on the existing stress starts. No reselection.')
    for label in ('all', *CASES):
        use = np.ones(len(c), dtype=bool) if label == 'all' else c.index.get_level_values('condition') == label
        for arm in ARMS:
            g = df[df.tag == arm].set_index(KEYS[:3]).sort_index()
            assert c.index.equals(g.index)
            a, b = g.loc[use, OUTCOMES], c.loc[use, OUTCOMES]
            delta = (b-a).groupby(level='seed').mean().to_numpy()
            lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975], axis=0)
            print(label, len(a), 'pairs,', arm, 'and C, C minus', arm, 'with 95% paired intervals')
            for j, key in enumerate(OUTCOMES):
                vals = [d[key].sum() if j < 3 else d[key].mean() for d in (a, b)]
                scale = 100 if j < 3 else 1
                units = 'pp' if j < 3 else ('m/s^3' if key == 'jerk' else 'ratio')
                print(f'  {key:10s} {vals[0]:8.4f} {vals[1]:8.4f}  '
                      f'{scale*delta[:,j].mean():+.4f} [{scale*lo[j]:+.4f}, {scale*hi[j]:+.4f}] {units}')


def main():
    global sim, CHOICES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.workers < 1 or not __debug__:
        p.error('Use a positive worker count and enabled assertions')
    folder = OUT if args.rerun else HERE
    CHOICES, _ = design.lock(folder)
    assert CHOICES['Gmatch'] == 'G' + CHOICES['C'][1:] and CHOICES['G'] != CHOICES['Gmatch']
    first = stress.validate(pd.read_csv(folder/'stress.csv', float_precision='round_trip'),
                            SEEDS, SCENES, CHOICES['C'])
    archive = HERE / 'stress_static.csv'
    if not args.rerun:
        report(validate(pd.read_csv(archive, float_precision='round_trip'), CHOICES), first)
        return
    import simulate as sim
    sim.prepare()
    sim.LIBS = {CHOICES[k]: sim.compile_arm(CHOICES[k]) for k in ARMS}
    jobs = list(product(SEEDS, SCENES, CASES))
    print('Locked static controls', [CHOICES[k] for k in ARMS], flush=True)
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=worker,
                             mp_context=get_context('fork')) as pool:
        for i, group in enumerate(pool.map(pair, jobs), 1):
            rows.extend(group)
            if i % 12 == 0 or i == len(jobs):
                print(i, 'of', len(jobs), 'pairs', round(time.monotonic()-start, 1), 's', flush=True)
    df = validate(pd.DataFrame(rows), CHOICES)
    target = OUT / 'stress_static.csv'
    tmp = target.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(target)
    if archive.exists():
        pd.testing.assert_frame_equal(df, pd.read_csv(archive, float_precision='round_trip'),
                                      check_exact=False, atol=1e-8, rtol=1e-10)
    report(df, first)


if __name__ == '__main__':
    main()
