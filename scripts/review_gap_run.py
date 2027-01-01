"""Run the fixed two-sided pressure study in results/review_gap/protocol.md."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import hashlib
import itertools
import json
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mac_cbf.scenarios import AgentState, InteractiveTrafficEnv
from mac_cbf.eval_round3 import FIELDS, simulate
from mac_cbf.slot import slotlib
from scripts import run_round3 as r3

OUT = ROOT/'results/review_gap'
SEEDS = range(281000,281064)
METHODS = ('Slot','NoRear')


class Pressure(InteractiveTrafficEnv):
    """Only change the initial traffic and road, preserving simulator updates."""
    def __init__(self, cfg, lanes, braking):
        self.lanes, self.braking = lanes, braking
        super().__init__(cfg)

    def _init_braking_wave(self):
        self.cfg.ego_target_v = 22.
        self.cfg.ego_target_y = self.cfg.lane_y_min = 0.
        self.cfg.lane_y_max = (self.lanes-1)*3.7
        self.cfg.episode_steps = 80
        self.ego_state = np.array([0.,0.,18.,0.])
        front, rear, vf, vr, onset = self.rng.uniform([6,3,14,19,1],[24,15,19,25,3])
        self.init_draw = (front,rear,vf,vr,onset)
        self.agents = [
            AgentState(0,self.geom.length+front,0.,vf,0.,0.,0.,vf,
                       role='lead_brake' if self.braking else 'cruise',trigger_time=onset),
            AgentState(1,-self.geom.length-rear,0.,vr,0.,0.,0.,vr)
        ]


def run(job):
    seed, lanes, braking, method = job
    def env_factory(config):
        nonlocal env
        env = Pressure(config,lanes,braking)
        return env
    env = None
    row, x = simulate(r3.net, r3.refs, method, 'braking_wave', 'nominal', seed,
                      environment=env_factory)
    assert env.cfg.episode_steps == 80 and row['steps'] == len(x)
    row.update(lanes=lanes,braking=braking, scenario='pressure')
    row.update(zip(('gap_f','gap_r','v_f','v_r','onset'),env.init_draw))
    history = np.stack([env.true_history[i][6:] for i in (0,1)],axis=1)
    assert history.shape == (len(x),2,4)
    return row, x, history


def main():
    started = perf_counter()
    protocol = OUT/'protocol.md'
    files = [protocol,Path(__file__),ROOT/'results/revised/predictor.pt',
             ROOT/'results/revised/references.npz']
    files += [ROOT/'mac_cbf'/f for f in ('scenarios.py','eval_round3.py','slot.cpp',
              'slot.py','branch_rollout.cpp','dynamics.py','conformal.py','predictor.py')]
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (OUT/'input_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    jobs = list(itertools.product(SEEDS,(1,2),(0,1),METHODS))
    rows,steps,traffic = [],[],[]
    slotlib()
    with ProcessPoolExecutor(2,mp_context=mp.get_context('fork'),initializer=r3.init) as pool:
        for row,x,h in pool.map(run,jobs):
            rows.append(row)
            steps.append(x)
            traffic.append(h)
            if len(rows)%32 == 0:
                print(f'{len(rows)}/{len(jobs)} after {perf_counter()-started:.1f}s',flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == len(jobs)
    assert df.groupby('seed')[['gap_f','gap_r','v_f','v_r','onset']].nunique().eq(1).all().all()
    df.to_csv(OUT/'pressure.csv',index_label='run')
    np.savez_compressed(OUT/'pressure_steps.npz',steps=np.vstack(steps),traffic=np.vstack(traffic),
                        fields=FIELDS,offsets=np.cumsum([0]+list(map(len,steps))))
    print(df.groupby(['method','lanes','braking'])[['collided','near','goal']].sum())


if __name__ == '__main__':
    main()
