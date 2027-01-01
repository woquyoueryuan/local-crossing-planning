"""Synthetic experiments. See README.md in the distribution."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'


def verify():
    names = []
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        path = ROOT/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Missing or altered file: {name}')
        names.append(name)
    print(f'Checked {len(names)} packaged files.', flush=True)


def start():
    if not __debug__:
        raise SystemExit('Use normal Python without -O so all consistency checks run.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', nargs='?', default='smoke',
                        choices=('verify','smoke','reactive','passive','layout','shift','fresh','cutins','blocked'))
    args = parser.parse_args()
    verify()
    if args.experiment == 'verify':
        return
    run(args.experiment)


def run(study):
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from scripts import run_tits_revision_experiments as rev
    from scripts import review_gap_run as gap, review_gap_check as check, review_shift
    from scripts import review_gap_measure as metrics
    from scripts.follower import braking_dv
    from mac_cbf import joint6, limited6, response6, retain6
    from mac_cbf.urban import UrbanTraffic, PassiveUrbanTraffic
    from mac_cbf.transfer import PerturbedTraffic
    from mac_cbf.scenarios import InteractiveTrafficEnv

    methods = ('Slot','FullWidth','NoSweep','FrenetOpt','MPPI')
    r3 = rev.r3_mod
    lib = rev.build_static_env_lib()
    rev._init_worker(str(lib))
    r3.net, r3.refs = rev._G_NET, rev._G_REFS
    records = []
    out = ROOT/'results'/'synthetic'
    out.mkdir(exist_ok=True, parents=True)

    def record(panel, row):
        keep = ('method','scenario','shift','seed','steps','horizon','collided','outside',
                'near','goal','progress_ratio','min_clearance','jerk','pass_time','pass_ok',
                'lateral_only','terminal_error','follower_braking_dv','follower_hard')
        row = {k:row[k] for k in keep if k in row}
        row['panel'] = panel
        row['delivered'] = 0. if row['collided'] or row['outside'] else row['progress_ratio']
        records.append(row)
        if study=='smoke' or len(records)%24 == 0:
            print(f"{len(records):4d}  {panel:10s} {row['seed']} {row['method']:14s} "
                  f"contact={row['collided']}  near={row['near']}  goal={row['goal']}  "
                  f"min clearance={row['min_clearance']:.5f} m", flush=True)

    def drive(panel, method, seed, noise='nominal', scene='intersection_cross'):
        env = {'reactive':UrbanTraffic, 'passive':PassiveUrbanTraffic,
               'layout':PerturbedTraffic, 'shift':InteractiveTrafficEnv,
               'fresh':InteractiveTrafficEnv}[panel]
        row = rev.run_episode(r3.net,r3.refs,method,scene,noise,seed,None,None,env,lib)
        record(panel,row)

    def limited(seed, arm, blocked=False):
        logged = []
        def capture(config):
            case = response6.Response6(config,'blocked')
            logged.append(case)
            return case
        env = capture if blocked else limited6.Limited
        job = ('highway_cutin','nominal',seed)
        if arm=='Retain':
            row,_ = retain6.simulate(r3.net,r3.refs,*job,env)
        else:
            row,_ = joint6.simulate(r3.net,r3.refs,arm,*job,environment=env)
        if blocked:
            trace = np.asarray(logged[0].log)[:,1]
            assert len(trace)==row['steps']
            row.update(follower_braking_dv=braking_dv(trace),follower_hard=int(trace.min()<=-3))
        record('blocked' if blocked else 'cutins',row)

    if study == 'smoke':
        check.example()
        for method in methods:
            drive('reactive',method,95000)
        for arm in ('Slot','NoRear'):
            row,steps,traffic = gap.run((281000,2,1,arm))
            dims = (row['ego_length']/2,row['ego_width']/2)
            ego = metrics.oriented(steps,dims)
            clearances = [metrics.distances(ego,metrics.oriented(traffic[:,j],dims)) for j in (0,1)]
            expected = np.where(steps[:,6]<=metrics.geometry.CONTACT,0.,steps[:,6])
            np.testing.assert_allclose(np.minimum(*clearances),expected,atol=1.e-7)
            record('pressure',row)
        for arm in ('Joint','Kinematic','NoExchange'):
            limited(171002,arm)
        for arm in ('Joint','NoBurden','Retain'):
            limited(191000,arm,True)
        # Use the actual follow-up runner, including its altered terminal cost.
        review_shift.probe = review_shift.probe_lib()
        for arm in ('Envelope','EnvelopeStatic','Terminal12'):
            row = review_shift.execute((274100,r3.SC[0],r3.SH[0],arm))
            record('recovery',row)
        fixture = json.loads((ROOT/'checks.json').read_text())
        seen = set()
        for row in records:
            key = f"{row['panel']}/{row['method']}"
            assert key not in seen
            seen.add(key)
            for k, expected in fixture[key].items():
                if not math.isclose(float(row[k]),expected,abs_tol=1.e-6,rel_tol=1.e-6):
                    raise AssertionError(f"{key}: {k}={row[k]}, archived {expected}")
        assert seen==set(fixture) and len(records)==16
        print(f'{len(seen)} runs matched archived synthetic endpoints.', flush=True)
    elif study in ('reactive','passive','layout'):
        seeds = range(94000,94016) if study=='layout' else range(95000,95024)
        noises = r3.SH if study=='layout' else ('nominal','shift_sensor')
        for i in seeds:
            for noise in noises:
                for arm in (*methods,'CEM384'):
                    drive(study,arm,i,noise)
    elif study in ('shift','fresh'):
        first = 93000 if study=='shift' else 96000
        for i in range(first,first+12):
            for noise in r3.SH:
                for scene in r3.SC:
                    for arm in ('Slot','EnvelopeStatic','Envelope','CEM384','FrenetOpt','MPPI'):
                        drive(study,arm,i,noise,scene)
    elif study == 'cutins':
        for first,n in [(171000,32),(181000,24),(192000,32)]:
            for i in range(first,first+n):
                for arm in ('Joint','NoExchange'):
                    limited(i,arm)
                if first==171000:
                    limited(i,'Kinematic')
    elif study=='blocked':
        for i in range(191000,191032):
            for arm in ('Joint','NoBurden','Retain'):
                limited(i,arm,True)

    df = pd.DataFrame(records)
    df.to_csv(out/(study+'.csv'),index=False)
    if study == 'cutins':
        df['cohort'] = df.seed//1000
        df['stratum'] = np.where(df.seed//2%2==1,'lower f','upper f')
        print(df.groupby(['cohort','stratum','method']).collided.agg(['sum','size']))
    elif study!='smoke':
        print(df.groupby('method').agg(n=('seed','size'),contacts=('collided','sum'),
              near=('near','sum'), goals=('goal','sum'), delivered=('delivered','mean')))
        if study=='blocked':
            print(df.groupby('method').agg(mean_braking=('follower_braking_dv','mean'),
                                           hard_braking=('follower_hard','sum')))
    if study in ('reactive','passive','layout'):
        paired = df.pivot(index=['seed','shift'], columns='method', values='pass_time')
        assert len(paired)==48 and paired.notna().all().all()
        print('Mean penalized passage times (s)')
        print(paired.mean())
        print('Slot minus FullWidth (s):', (paired.Slot-paired.FullWidth).mean())
    print(f'Wrote results/synthetic/{study}.csv')


if __name__=='__main__':
    start()
