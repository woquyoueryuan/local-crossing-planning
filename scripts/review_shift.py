"""Frozen non-crossing replication and terminal-error probe. No source is overwritten."""
import argparse
import hashlib
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
import sys, subprocess, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_tits_revision_experiments as rev
import numpy as np
import pandas as pd
import torch

OUT = ROOT / 'results' / 'review_shift'
SC = [rev.r3_mod.SC[i] for i in [0,1,3]]
ARMS = ['EnvelopeStatic','Envelope','Terminal12']
KEYS = ['seed','scenario','shift']
METRICS = ['near','collided','outside','goal','lateral_only','low_progress','delivered','terminal_error','jerk']
FILES = ['mac_cbf/slot4.cpp','mac_cbf/branch_rollout.cpp','mac_cbf/scenarios.py',
         'scripts/run_tits_revision_experiments.py','results/revised/predictor.pt',
         'results/revised/references.npz','results/review_shift/protocol.md','scripts/review_shift.py']


def probe_lib():
    source=(ROOT/'mac_cbf/slot4.cpp').read_text()
    token='3.*sq(p.y-ystar)+1.4*sq'
    assert source.count(token)==1
    source=source.replace(token,'12.*sq(p.y-ystar)+1.4*sq')
    h=hashlib.sha256(source.encode()+(ROOT/'mac_cbf/branch_rollout.cpp').read_bytes()).hexdigest()[:16]
    lib=OUT/f'terminal_{h}.so'
    tmp=lib.with_suffix(f'.{os.getpid()}.tmp')
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra','-I',str(ROOT/'mac_cbf'),
                    '-x','c++','-','-o',str(tmp)],input=source.encode(),check=True)
    tmp.replace(lib)
    return lib


class TrackedEnv(rev.InteractiveTrafficEnv):
    last=None

    def step(self,action):
        state,obs,info=super().step(action)
        TrackedEnv.last = (float(state[1]),float(self.cfg.ego_target_y))
        return state,obs,info


def setup(static,terminal):
    global probe
    torch.set_num_threads(1)
    rev._init_worker(str(static))
    probe=terminal


def execute(job):
    seed,scene,noise,arm=job
    alt=arm=='Terminal12'
    row=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope' if alt else arm,scene,noise,seed,None,None,
                        TrackedEnv,probe if alt else rev._G_SO)
    y,ref=TrackedEnv.last
    err=abs(y-ref)
    eligible=not row['event'] and row['progress_ratio']>=.6
    assert int(eligible and err<=1)==row['goal']
    row.update(method=arm,terminal_y=y,terminal_error=err,lateral_only=int(eligible and err>1),
               low_progress=int(not row['event'] and row['progress_ratio']<.6))
    assert sum(row[k] for k in ['event','lateral_only','low_progress','goal'])==1
    return {k:v for k,v in row.items() if k not in ('avg_ms','p95_ms','avg_plan_ms','fallback_ticks','fallback_any','pass_time','pass_ok')}


def summarize(df):
    old=df[df.seed<100000]
    assert len(old)==108
    print(old.groupby('scenario')[['goal','lateral_only','collided']].sum())
    fresh=df[df.seed>=100000]
    assert len(fresh)==648 and not fresh.duplicated(KEYS+['method']).any()
    assert fresh.groupby(['method','seed']).size().eq(9).all()
    rows=[]
    for label,part in [('check',old),('new',fresh)]:
        for (arm,scenario),d in list(part.groupby(['method','scenario']))+[((m,'ALL'),x) for m,x in part.groupby('method')]:
            rows.append(dict(panel=label,method=arm,scenario=scenario,n=len(d),
                             **{k:d[k].sum() if k in METRICS[:6] else d[k].mean() for k in METRICS}))
    summ=pd.DataFrame(rows)
    summ.to_csv(OUT/'summary.csv',index=False)
    print(summ.round(5).to_string(index=False))
    rng=np.random.default_rng(13777)
    draws=rng.integers(0,24,size=(10000,24))
    diffs=[]
    for a,b in [('Envelope','EnvelopeStatic'),('Terminal12','Envelope')]:
        x,y=[fresh[fresh.method==m].set_index(KEYS).sort_index()[METRICS] for m in [a,b]]
        assert x.index.equals(y.index)
        pairs=x-y
        mean=pairs.groupby(level=0).mean()
        lo,hi=np.quantile(mean.to_numpy()[draws].mean(1),[.025,.975],axis=0)
        for i,k in enumerate(METRICS):
            diffs.append(dict(left=a,right=b,metric=k,delta=mean[k].mean(),lower=lo[i],upper=hi[i],
                              less=(pairs[k]<0).sum(),greater=(pairs[k]>0).sum()))
    paired=pd.DataFrame(diffs)
    paired.to_csv(OUT/'contrasts.csv',index=False)
    print(paired.round(5).to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--summary',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not args.summary:
        start=time.monotonic()
        todo=list(product(range(96000,96012),SC,rev.r3_mod.SH,['Envelope']))
        todo+=list(product(range(274100,274124),SC,rev.r3_mod.SH,ARMS))
        pd.DataFrame(todo,columns=KEYS+['method']).to_csv(OUT/'schedule.csv',index=False)
        (OUT/'inputs.sha256').write_text(''.join(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()+'  '+f+'\n' for f in FILES))
        libs=(rev.build_static_env_lib(),probe_lib())
        print('Executing',len(todo),'assigned drives',flush=True)
        with ProcessPoolExecutor(args.workers,initializer=setup,initargs=libs,mp_context=mp.get_context('fork')) as pool:
            rows=[]
            for r in pool.map(execute,todo,chunksize=2):
                rows.append(r)
                if len(rows)%36==0:
                    pd.DataFrame(rows).to_csv(OUT/'drives.csv',index=False)
                    print(len(rows),'/',len(todo),round(time.monotonic()-start,1),'s',flush=True)
        assert len(rows)==len(todo)
    summarize(pd.read_csv(OUT/'drives.csv'))
