"""Paired sensor stress runs and observer errors on the common-time policy's histories."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import time
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import design

HERE = Path(__file__).resolve().parent
SEEDS = range(488000, 488016)
CASES = ('scale06', 'scale14', 'bursts')
SCENES = tuple(design.SCENES)
ARMS = ('G0', 'C')
PHASES = ('clean', 'noisy', 'recovery')
ERRORS = ('xy', 'lateral', 'speed', 'heading_deg')
KEYS = ['seed', 'scenario', 'condition', 'tag']


def phase(t, case):
    if t < 45:
        return 'clean'
    if case == 'bursts' and not (45 <= t < 75 or 105 <= t < 135):
        return 'recovery'
    return 'noisy'


def environment(base, case):
    """Change observations alone, leaving the driver's sensor-shift dynamics intact."""
    class Stress(base):
        def __init__(self, cfg):
            self.streams = []
            self.second = np.random.default_rng([cfg.seed, 6143, 2])
            super().__init__(cfg)
            assert cfg.shift == 'shift_sensor' and cfg.shift_start_step == 45
            assert cfg.dt == .1 and cfg.episode_steps == 160

        def get_observed_agent_states(self):
            noisy = phase(self.step_idx, case) == 'noisy'
            active, first = self.shift_active, self.sensor_rng
            try:
                self.shift_active = noisy
                if case == 'bursts' and self.step_idx >= 105:
                    self.sensor_rng = self.second
                obs = super().get_observed_agent_states()
            finally:
                self.shift_active, self.sensor_rng = active, first
            if noisy:
                for ag in self.agents:
                    reading = obs[ag.agent_id]
                    if case == 'bursts':
                        reading[1] += .45
                    else:
                        center = ag.as_array()
                        scale = .6 if case == 'scale06' else 1.4
                        obs[ag.agent_id] = center + scale * (reading - center)
            return obs

        def step(self, action):
            result = super().step(action)
            self.streams.append(tuple(generator.bit_generator.state for generator in
                                      (self.rng, self.sensor_rng, self.second)))
            return result

    return Stress


def instrument(active, original):
    """Neither observer receives the simulator, a perturbation label or true poses."""
    class WithShadow(active):
        def __init__(self, geom, method, so_path):
            super().__init__(geom, method, so_path)
            self.shadow = original(geom, method, so_path)
            self.record = []

        def observe(self, obs, geos):
            baseline = self.shadow.observe(obs, geos)
            tracked = super().observe(obs, geos)
            self.record.append((tuple(obs), self.timer, baseline[:, :4].copy(),
                                tracked[:, :4].copy()))
            return tracked

    return WithShadow


def error_sum(predicted, true):
    delta = predicted - true
    yaw = (delta[:, 3] + np.pi) % (2*np.pi) - np.pi
    return np.array([np.hypot(delta[:, 0], delta[:, 1]).sum(),
                     np.abs(delta[:, 1]).sum(), np.abs(delta[:, 2]).sum(),
                     np.abs(np.rad2deg(yaw)).sum()])


def tracking(row, env, log):
    """Join estimates to ground truth only after the completed run."""
    n = row['steps']
    metrics = ['ticks', 'trigger', 'active', 'tracks'] + [
        label+'_'+key for label in ('old', 'new') for key in ERRORS]
    values = {key: np.zeros(len(metrics)) for key in PHASES}
    if log is not None:
        assert len(log) == n == row['samples']
        for t, (ids, timer, old, new) in enumerate(log):
            # Each history ends with the state after the final command.
            true = np.array([env.true_history[i][t-n-1] for i in ids])
            assert old.shape == new.shape == true.shape and len(ids) > 0
            sample = np.r_[1, int(timer == 5), int(timer > 0), len(ids),
                           error_sum(old, true), error_sum(new, true)]
            label = phase(t, row['condition'])
            values[label] += sample
            if label == 'recovery':
                values['clean'] += sample
    for label, totals in values.items():
        for j, (metric, total) in enumerate(zip(metrics, totals)):
            row[label+'_'+metric] = int(total) if j < 4 else float(total)


def init_worker():
    global ACTIVE, ORIGINAL_ENV
    sim.init()
    ACTIVE, ORIGINAL_ENV = sim.MODEL, sim.Capture
    sim.MODEL = instrument(ACTIVE, sim.BASE)


def drive(seed, scene, case, arm):
    sim.Capture = environment(ORIGINAL_ENV, case)
    tag = 'G0' if arm == 'G0' else POLICY
    r = sim.run_one((seed, scene, 'shift_sensor', tag))
    env = sim.Capture.instance
    assert r.pop('shift') == 'shift_sensor'
    r.update(condition=case, tag=arm, policy=tag)
    tracking(r, env, None if arm == 'G0' else sim.MODEL.last.record)
    assert len(env.streams) == r['steps']
    return r, env.streams


def paired(job):
    seed, scene, smoke = job
    rows, histories = [], {}
    for case, arm in product(CASES, ARMS):
        row, stream = drive(seed, scene, case, arm)
        rows.append(row)
        for (prior, _), other in histories.items():
            # Compare all shared ticks, even if one run terminates early.
            for t, (a, b) in enumerate(zip(stream, other), start=1):
                assert a[0] == b[0]
                if prior == case or 'bursts' not in (case, prior) or t < 75:
                    assert a == b
        histories[case, arm] = stream

    if smoke:
        assert rows[-1]['recovery_ticks'] > 0
        sim.MODEL = ACTIVE
        bare = sim.run_one((seed, scene, 'shift_sensor', POLICY))
        for key, x in bare.items():
            if key not in ('tag', 'shift'):
                assert x == rows[-1][key], key
    return rows


def validate(df, seeds, scenes, policy):
    expected = list(product(seeds, scenes, CASES, ARMS))
    assert list(df[KEYS].itertuples(index=False, name=None)) == expected
    assert not df.isna().any().any() and np.isfinite(df.select_dtypes('number')).all().all()
    new = df.tag == 'C'
    assert (df.policy == np.where(new, policy, 'G0')).all()
    assert (df.steps.between(1, 160) & (df.steps % 1 == 0)).all()
    assert ((df.steps == 160) | (df.collided == 1)).all()
    assert (df.min50.between(0, df.min_clearance+1.e-8)).all()
    for hz, near, contact in [('min50', 'near50', 'contact50'),
                               ('min_clearance', 'near', 'collided')]:
        assert (df[near] == (df[hz] < .50)).all()
        assert (df[contact] == (df[hz] <= 1.e-4)).all()
    assert (df.goal == ((df.delivered >= .6) & (df.lateral <= 1.))).all()
    event = (df.collided == 1) | (df.outside == 1)
    np.testing.assert_allclose(df.delivered, np.where(event, 0., df.progress_ratio),
                               atol=1e-10, rtol=0)
    assert (df.samples == np.where(new, df.steps, 0)).all()
    assert (df.clean_active + df.noisy_active == df.active).all()
    assert (df.clean_ticks + df.noisy_ticks == df.samples).all()
    for label in PHASES:
        cols = df.filter(regex='^'+label+'_')
        assert (cols >= 0).all().all() and (cols[~new] == 0).all().all()
        ticks, tracks, raw, active = [df[label+'_'+k] for k in
                                      ('ticks', 'tracks', 'trigger', 'active')]
        assert (cols[ticks == 0] == 0).all().all()
        assert ((raw <= active) & (active <= ticks) & (ticks <= tracks)).all()
        assert ((tracks % ticks.clip(lower=1)) == 0).all()
        for key in ('old', 'new'):
            assert (df[label+'_'+key+'_xy'] >= df[label+'_'+key+'_lateral']).all()
    for row in df[new].itertuples():
        gap = min(30, max(0, row.steps-75)) + max(0, row.steps-135)
        recovery = gap if row.condition == 'bursts' else 0
        assert row.recovery_ticks == recovery and row.clean_ticks == min(45, row.steps)+recovery
    assert (df.recovery_ticks <= df.clean_ticks).all()
    return df


def report(df, seeds):
    sample = np.random.default_rng(488016).integers(0, len(seeds), (10000, len(seeds)))
    outcomes = ['near50', 'contact50', 'goal', 'delivered', 'jerk']
    for label in ('all', *CASES):
        sub = df if label == 'all' else df[df.condition == label]
        arms = [sub[sub.tag == tag].set_index(KEYS[:3]).sort_index() for tag in ARMS]
        assert arms[0].index.equals(arms[1].index)
        print(label, len(arms[0]), 'pairs, C minus G0, binary effects in percentage points')
        delta = (arms[1][outcomes]-arms[0][outcomes]).groupby(level=0).mean().to_numpy()
        lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975], axis=0)
        for j, key in enumerate(outcomes):
            is_flag = j < 3
            raw = [d[key].sum() if is_flag else d[key].mean() for d in arms]
            scale = 100 if is_flag else 1
            print(f'  {key:10s} {raw[0]:8.4f} {raw[1]:8.4f}  '
                  f'{scale*delta[:,j].mean():+.4f} [{scale*lo[j]:+.4f}, {scale*hi[j]:+.4f}]')
        totals = arms[1].sum(numeric_only=True)
        for phase_name in PHASES:
            prefix = phase_name+'_'
            ticks, count = totals[prefix+'ticks'], totals[prefix+'tracks']
            if not ticks:
                continue
            print(f'  {phase_name:8s} ticks={ticks:g} tracks={count:g} '
                  f'trigger={totals[prefix+"trigger"]/ticks:.4f} active={totals[prefix+"active"]/ticks:.4f}')
            for which in ['old', 'new']:
                errors = [totals[prefix+which+'_'+key]/count for key in ERRORS]
                print('   ', which, 'mean absolute errors xy, lateral, speed, heading(deg)',
                      ' '.join(f'{x:.5f}' for x in errors))


def main():
    global sim, POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--rerun', action='store_true')
    mode.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--lock', type=Path, default=HERE)
    args = parser.parse_args()
    if args.workers < 1 or not __debug__:
        parser.error('Use positive --workers with assertions enabled')
    archive = HERE/'stress.csv'
    POLICY = (next(tag for tag in design.CONFIGS if tag.startswith('C_')) if args.smoke
              else design.lock(args.lock)[0]['C'])
    if not (args.rerun or args.smoke):
        report(validate(pd.read_csv(archive, float_precision='round_trip'),
                        SEEDS, SCENES, POLICY), SEEDS)
        return
    import simulate as sim
    sim.prepare()
    sim.LIBS = {tag: sim.compile_arm(tag) for tag in ['G0', POLICY]}
    seeds, scenes = ([488999], [SCENES[1]]) if args.smoke else (SEEDS, SCENES)
    jobs = [(seed, scene, args.smoke) for seed, scene in product(seeds, scenes)]
    start = time.monotonic()
    rows = []
    print('Running', len(jobs), 'paired groups', POLICY, flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker,
                             mp_context=get_context('fork')) as pool:
        for i, group in enumerate(pool.map(paired, jobs), 1):
            rows.extend(group)
            if i % 4 == 0 or i == len(jobs):
                print(i, 'of', len(jobs), 'groups', round(time.monotonic()-start, 1), 's', flush=True)
    df = validate(pd.DataFrame(rows), seeds, scenes, POLICY)
    if args.smoke:
        print('Six stress drives passed. Shadow observer did not change the checked C drive.')
        return
    target = sim.OUT/'stress.csv'
    tmp = target.with_suffix('.tmp')
    df.to_csv(tmp, index=False)
    tmp.replace(target)
    if archive.exists():
        pd.testing.assert_frame_equal(df, pd.read_csv(archive, float_precision='round_trip'),
                                      check_exact=False, atol=1e-8, rtol=1e-10)
    report(df, seeds)


if __name__ == '__main__':
    main()
