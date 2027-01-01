"""Measurements for the prewritten pressure protocol and fixed-replay audit."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import math
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mac_cbf.branch import robust_observations
from scripts import contacts_round3 as geometry

OUT = ROOT/'results/review_gap'
TOL = 1.e-8
ARMS = ('slot','norear')


def launch(ego, others, ystar, vstar):
    """First filtered estimates have no prior controller memory. No speed cap in Prop. 1."""
    x,y,_,h,l,w = ego
    el = l*abs(math.cos(h))+w*abs(math.sin(h))
    ew = w*abs(math.cos(h))+l*abs(math.sin(h))
    lower, upper = 0.,math.inf
    L, U = 0.,vstar
    invalid = False
    neighbors = {'front':[], 'rear':[]}
    demands = []
    for vid,(px,py,v,head,hl,hw) in others.items():
        c,s = math.cos(head),math.sin(head)
        dx = px-x
        d = abs(dx)-l-hl
        u = v*c
        if c > .8 and abs(py-ystar) < w+hw+.15 and d>0:
            if dx>=0:
                U = min(U,max(0.,u+.48*(d-2.-.9*u)))
            else:
                L = max(L,u-.65*max(0.,d-1.5-.65*u))
        gy = abs(py-y)-ew-hl*abs(s)-hw*abs(c)
        if abs(s)>.5 or c<=.75 or gy>=.55:
            continue
        gx = abs(dx)-el-hl*abs(c)-hw*abs(s)
        neighbors['front' if dx>=0 else 'rear'].append((gx,vid))
        z = gx-1.45
        demands.append((z,u,dx>=0))
        if z<0:
            invalid = True
        elif dx<0:
            lower = max(lower,u-5*(math.sqrt(1.1**2+.4*z)-1.1))
        elif z<=.13*u:
            upper = min(upper,z/.13)
        else:
            upper = min(upper,u+5*(math.sqrt(1.23**2+.4*(z-.13*u))-1.23))
    empty = invalid or lower>upper
    # Independently test membership at endpoints, a midpoint and fixed probe speeds.
    for q in (0.,lower,upper,.5*(lower+upper),10.,20.,30.,35.):
        if not np.isfinite(q):
            continue
        feasible = True
        for z,u,f in demands:
            closing = max(0.,q-u if f else u-q)
            if z - .13*q*f -1.1*closing - .1*closing**2 < -1.e-9:
                feasible = False
                break
        assert feasible == (not empty and lower-1.e-10<=q<=upper+1.e-10)
    ids = {key:min(val)[1] if val else None for key,val in neighbors.items()}
    label = 'compatible' if L<=U else ('opposed' if U<vstar else 'cruise_limited')
    return dict(L=L,U=U,group=label,empty=int(empty),negative_D=int(invalid),
                lower=lower if not invalid else np.nan,upper=upper if not invalid else np.nan,
                n_front=len(neighbors['front']),n_rear=len(neighbors['rear'])),ids


def oriented(poses,ego_geometry):
    return np.column_stack((poses[:,:4],np.tile(ego_geometry,(len(poses),1))))


def distances(a,b):
    return np.where((d:=geometry.gaps(a,b))<=geometry.CONTACT,0.,d)


def realized(ego, tick, bodies, ids, fixed, expected):
    # tick=0 denotes the first post-command frame. No visibility cutoff for scoring.
    a = ego[tick]
    rx,_ = geometry.relative(a,bodies)
    gap = distances(a,bodies)
    min_gap = np.full(len(ego),np.inf)
    np.minimum.at(min_gap,tick,gap)
    np.testing.assert_allclose(min_gap,np.where(expected<=geometry.CONTACT,0.,expected),
                               atol=1.e-7,rtol=1.e-10)
    out = {}
    for side, mask in (('front',rx>=0),('rear',rx<0)):
        for prefix,use in (('',mask),('initial_',ids==fixed[side])):
            label = prefix+side
            out[label+'_frames'] = len(np.unique(tick[use]))
            out[label+'_m'] = float(gap[use].min()) if use.any() else np.nan
    return out


def endpoints(rec,data):
    np.testing.assert_allclose(abs(data[-1,1]-rec.target_y),rec.lateral_error,atol=1.e-10)
    assert (data[:,6].min()<=geometry.CONTACT) == bool(rec.collided)
    return dict(contact=rec.collided,near=rec.near,progress=rec.progress_ratio,
                goal=rec.goal,lateral_m=rec.lateral_error,jerk=rec.jerk,
                terminal_step=rec.steps,outside=rec.outside)


def commands(x,y):
    length = min(len(x),len(y))
    changed = (np.abs(x[:length,4:6]-y[:length,4:6])>TOL).any(axis=1)
    return dict(common_ticks=length,guide_changed=int(abs(x[0,26]-y[0,26])>TOL),
                first_changed=int(changed[0]),ever_changed=int(changed.any()),
                changed_ticks=int(changed.sum()))


def pressure():
    df = pd.read_csv(OUT/'pressure.csv',float_precision='round_trip')
    with np.load(OUT/'pressure_steps.npz') as f:
        data,traffic,offsets = f['steps'],f['traffic'],f['offsets']
        assert f['fields'].tolist()[26]=='acc_ref'
    np.testing.assert_array_equal(offsets[1:]-offsets[:-1],df.steps)
    rows = []
    for (seed,lanes,braking),pair in df.groupby(['seed','lanes','braking']):
        s,n = pair.itertuples(index=False)
        assert s.method=='Slot' and n.method=='NoRear'
        jobs = [(k,data[offsets[k.run]:offsets[k.run+1]],traffic[offsets[k.run]:offsets[k.run+1]])
                for k in (s,n)]
        geom = (s.ego_length/2,s.ego_width/2)
        ego = (s.x0,s.y0,18.,s.h0,*geom)
        others = {0:(s.gap_f+s.ego_length,0.,s.v_f,0.,*geom),
                  1:(-s.gap_r-s.ego_length,0.,s.v_r,0.,*geom)}
        state,fixed = launch(ego,others,s.target_y,s.target_v)
        assert fixed==dict(front=0,rear=1)
        row = dict(seed=seed,lanes=lanes,braking=braking,**state,
                   **commands(jobs[0][1],jobs[1][1]))
        length = row['common_ticks']
        for arm,(record,x,h) in zip(ARMS,jobs):
            v = endpoints(record,x)
            t = np.repeat(np.arange(length),2)
            ids = np.tile([0,1],length)
            ego_boxes = oriented(x,geom)
            vehicles = [oriented(h[:,j,:],geom) for j in (0,1)]
            # Recompute full-drive OBB clearance from saved realized states, including all terminal contacts.
            gf,gr = [distances(ego_boxes,b) for b in vehicles]
            np.testing.assert_allclose(np.minimum(gf,gr),np.where(x[:,6]<=geometry.CONTACT,0.,x[:,6]),
                                       rtol=1.e-10,atol=1.e-7)
            v.update(realized(ego_boxes[:length],t,oriented(h[:length].reshape(-1,4),geom),
                              ids,fixed,x[:length,6]))
            dv = -np.diff(np.r_[record.v_r,h[:,1,2]])
            v.update(brake_mps=np.maximum(0.,dv[:length]).sum(),
                     brake_full_mps=np.maximum(0.,dv).sum(),
                     background_contact=int((distances(*vehicles)==0).any()),
                     front_contact=int((gf==0).any()),rear_contact=int((gr==0).any()))
            row.update({arm+'_'+k:z for k,z in v.items()})
        rows.append(row)
    pairs = pd.DataFrame(rows)
    assert len(pairs)==256 and pairs.groupby('seed').size().eq(4).all()
    pairs.to_csv(OUT/'pressure_pairs.csv',index=False)
    print(pd.crosstab(pairs.group,pairs['empty']))


if __name__=='__main__':
    pressure()
