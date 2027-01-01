"""Independent checks on the processed gap results and executed pressure trajectories."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.review_gap_measure import launch,OUT
from mac_cbf.dynamics import EgoLimits,VehicleGeometry,step_ego_dynamics


def example():
    ego = (0.,0.,12.,0.,2.25,1.)
    rear = (-4.5-2.65,0.,14.,0.,2.25,1.)
    for gap,expected in ((9.27,14.),(4.08,11.)):
        front=(4.5+gap,0.,10.,0.,2.25,1.)
        q,_ = launch(ego,{0:front,1:rear},0.,12.)
        np.testing.assert_allclose([q['lower'],q['upper']],[13.,expected])
        assert bool(q['empty']) == (expected<13.)
    # Coincidentally infeasible because of a negative D, and a high follower
    # lower bound that is feasible in the absence of a speed ceiling.
    q,_ = launch(ego,{0:(5.7,0.,10.,0.,2.25,1.)},0.,12.)
    assert q['empty'] and q['negative_D']
    q,_ = launch(ego,{0:(-6.,0.,36.,0.,2.25,1.)},0.,12.)
    assert q['lower']>30 and not q['empty']


def audit():
    hashes=json.loads((OUT/'input_hashes.json').read_text())
    for path,digest in hashes.items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    rows=pd.read_csv(OUT/'pressure.csv',float_precision='round_trip')
    with np.load(OUT/'pressure_steps.npz') as archive:
        x=archive['steps']
        h=archive['traffic']
        offsets=archive['offsets']
    assert len(rows)==512
    limits,geom = EgoLimits(),VehicleGeometry()
    for r in rows.itertuples():
        k=slice(offsets[r.run],offsets[r.run+1])
        t=x[k]
        assert len(t)==r.steps and r.horizon==80
        assert r.steps==80 or r.collided
        g=np.random.default_rng(r.seed).uniform([6.,3.,14.,19.,1.],[24.,15.,19.,25.,3.])
        np.testing.assert_allclose([r.gap_f,r.gap_r,r.v_f,r.v_r,r.onset],g)
        assert r.lo==-1.85 and r.hi==(r.lanes-1)*3.7+1.85
        s=np.array([0.,0.,18.,0.])
        prev=np.vstack([s,t[:-1,:4]])
        rebuilt=np.array([step_ego_dynamics(state,u,.1,limits,geom)
                          for state,u in zip(prev,t[:,4:6])])
        np.testing.assert_allclose(rebuilt,t[:,:4],rtol=0,atol=1.e-10)
        np.testing.assert_allclose(h[k,:,1],0.)
        if r.method=='NoRear':
            prior=rows.iloc[r.run-1]
            assert prior.method=='Slot' and prior.seed==r.seed and prior.lanes==r.lanes
            assert prior.braking==r.braking
            i=offsets[r.run-1]
            n=min(prior.steps,r.steps)
            changed=np.flatnonzero((x[i:i+n,4:6]!=t[:n,4:6]).any(axis=1))
            same=int(changed[0]) if len(changed) else n
            np.testing.assert_array_equal(h[i:i+same],h[k][:same])
    print(f'Input fingerprints, matched initial draws, common histories and {len(x)} ego transitions verified.')


if __name__=='__main__':
    example()
    audit()
