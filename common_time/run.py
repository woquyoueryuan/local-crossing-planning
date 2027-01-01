"""Equal-budget calibration and held-out test. Run from the release root."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import ctypes as ct
import csv
import hashlib
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import run_synthetic
from scripts import run_tits_revision_experiments as rev
from scripts.grid import Capture, measure
import numpy as np
import pandas as pd
import torch

OUT=ROOT/'results/common_time'
ARMS=('Static','Dynamic','Swept')
SC=('highway_cutin','onramp_merge','braking_wave')
SH=('shift_behavioral','shift_multimodal','shift_sensor')
GRID=list(product((.90,1.20,1.50),(125,250)))
COUNTS=('pairs','raised','rescued','steps_scored','cost_changed','zero_to_clear')
KEY=('method','setting','seed','scenario','shift')
FIELDS=('min_clearance','near','collided','outside','goal','delivered','jerk','steps')
CACHE={}


def patch(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)


def build(spec):
    arm,k=spec
    onset,weight=GRID[k]
    source=(ROOT/'mac_cbf/slot4.cpp').read_text()
    source=patch(source,'weight*125.*sq(max(0.,.90-margin))',
                 f'weight*{weight}.*sq(max(0.,{onset:.2f}-margin))')
    if arm=='Static':
        source=patch(source,'const double rx=.05*(vx-o.vx),ry=.05*(p.v*s-o.vy);',
                     'const double rx=0.,ry=0.;')
    elif arm=='Swept':
        source='#include "common_time.h"\n'+source
        source=patch(source,'double side=0.,press=0.,','double prior_margin=100.; double side=0.,press=0.,')
        source=patch(source,'margin=min(margin,safe);','''
               prior_margin=min(prior_margin,safe);
               const double p4[]={c*dx+s*dy,c*dy-s*dx,b.c*dx+b.s*dy,b.c*dy-b.s*dx};
               const double h4[]={g.l+b.l*C+b.w*S,g.w+b.l*S+b.w*C,
                                  b.l+g.l*C+g.w*S,b.w+g.l*S+g.w*C};
               const double q4[]={c*rx+s*ry,c*ry-s*rx,b.c*rx+b.s*ry,b.c*ry-b.s*rx};
               const double joint=common_minimum(p4,h4,q4,safe);
               ++observed[0];
               observed[1]+=joint-safe>1.e-8;
               observed[2]+=(safe<=0. && joint>1.e-8);
               observed[5]+=(safe<=0. && dg>1.e-8);
               margin=min(margin,joint);''')
        source=patch(source,'z.reserve=min(z.reserve,margin);',f'''
            if(prior_margin<100.) {{
               ++observed[3];
               observed[4]+=min({onset:.2f},margin)-min({onset:.2f},prior_margin)>1.e-8;
            }}
            z.reserve=min(z.reserve,margin);''')
    else:
        assert arm=='Dynamic'
    uid=hashlib.sha256(source.encode()+(HERE/'common_time.h').read_bytes()+
                       (ROOT/'mac_cbf/branch_rollout.cpp').read_bytes()).hexdigest()[:16]
    path=OUT/f'{arm}_{k}_{uid}.so'
    if not path.is_file():
        tmp=path.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['g++','-O3','-fPIC','-shared','-std=c++17','-I',str(ROOT/'mac_cbf'),
                        '-I',str(HERE),'-x','c++','-','-o',str(tmp)],input=source.encode(),check=True)
        tmp.replace(path)
    return path


def execute(job):
    arm,k,seed,scene,shift=job
    lib=LIBS[(arm,k)]
    if arm=='Swept' and lib not in CACHE:
        handle=ct.CDLL(str(lib))
        handle.read_counts.argtypes=[ct.POINTER(ct.c_uint64)]
        handle.read_counts.restype=None
        CACHE[lib]=handle
    rec=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope',scene,shift,seed,None,None,Capture,lib)
    ten,fifty,err=measure(Capture.instance)
    assert abs(ten-rec['min_clearance'])<1e-7 and err<1e-7 and fifty<=ten+1e-10
    assert int(ten<=1e-4)==rec['collided']
    buf=(ct.c_uint64*6)()
    if arm=='Swept':
        CACHE[lib].read_counts(buf)
        assert 0<=buf[2]<=buf[5]<=buf[0] and buf[4]<=buf[3]<=buf[0]
    onset,weight=GRID[k]
    return {**dict(zip(KEY,job)), 'onset':onset,'weight':weight,
            **{f:rec[f] for f in FIELDS},'min50':fifty,'near50':int(fifty<.5),
            'contact50':int(fifty<=1e-4),'reconstruction_error':err, **dict(zip(COUNTS,buf))}


def panel(pool,file,seeds,specs):
    keys=[(a,k,s,x,y) for s,x,y in product(seeds,SC,SH) for a,k in specs]
    path=OUT/(file+'.csv')
    tmp=path.with_suffix('.partial')
    # Each unfinished run is a verified ordered prefix, never a new sample.
    if path.exists():
        df=pd.read_csv(path)
        assert list(df[list(KEY)].itertuples(index=False,name=None))==keys
        return df
    done=0
    if tmp.exists():
        old=pd.read_csv(tmp)
        done=len(old)
        assert list(old[list(KEY)].itertuples(index=False,name=None))==keys[:done]
        assert old.notna().all().all()
    with tmp.open('a') as f:
        writer=None
        for n,r in enumerate(pool.map(execute,keys[done:],chunksize=2),done+1):
            if writer is None:
                writer=csv.DictWriter(f,fieldnames=list(r))
                if done==0: writer.writeheader()
            writer.writerow(r)
            if n%54==0 or n==len(keys):
                f.flush()
                print(file,n,'/',len(keys),'elapsed',round(time.monotonic()-START,1),flush=True)
    tmp.replace(path)
    return pd.read_csv(path)


def select(cal):
    summary=cal.groupby(['method','setting']).agg(onset=('onset','first'),weight=('weight','first'),
        n=('seed','size'),C=('contact50','sum'),N=('near50','sum'),G=('goal','sum'),
        D=('delivered','mean'),J=('jerk','mean')).reset_index()
    assert (summary.n==90).all() and len(summary)==18
    summary['loss']=(.89-summary.D).clip(lower=0)+(.60-summary.G/summary.n).clip(lower=0)
    best=summary.sort_values(['loss','C','N','D','J','setting'],
                    ascending=[True,True,True,False,True,True]).drop_duplicates('method')
    choice={a:int(best[best.method==a].setting.iloc[0]) for a in ARMS}
    return choice,summary


def main(workers,stage):
    global LIBS,START
    START=time.monotonic()
    run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),HERE/'protocol.md',HERE/'common_time.h',ROOT/'mac_cbf/slot4.cpp',
           ROOT/'mac_cbf/branch_rollout.cpp',ROOT/'scripts/grid.py',ROOT/'scripts/run_tits_revision_experiments.py',
           ROOT/'results/revised/references.npz',ROOT/'results/revised/predictor.pt']
    hashes=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files)
    lock=OUT/'inputs.sha256'
    if lock.exists(): assert lock.read_text()==hashes, 'Use a fresh output directory after a source change'
    else: lock.write_text(hashes)
    configs=list(product(ARMS,range(len(GRID))))
    with ThreadPoolExecutor(max_workers=min(workers,5)) as compiler:
        LIBS=dict(zip(configs,compiler.map(build,configs)))
    print('Compiled all 18 policies',flush=True)
    with ProcessPoolExecutor(workers,mp_context=get_context('fork'),initializer=rev._init_worker,
                             initargs=(str(LIBS[('Dynamic',0)]),)) as pool:
        cal=panel(pool,'calibration',range(467000,467010),configs)
        choice,summary=select(cal)
        print(summary.to_string(index=False),flush=True)
        print('Frozen choices',choice,flush=True)
        summary.to_csv(OUT/'selection.csv',index=False)
        (OUT/'choice.json').write_text(json.dumps(choice,sort_keys=True)+'\n')
        if stage=='calibration':return
        panel(pool,'eval',range(468000,468032),list(choice.items()))
        if choice['Dynamic']!=choice['Swept']:
            panel(pool,'matched',range(468000,468032),[('Dynamic',choice['Swept'])])


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--stage',choices=['calibration','full'],default='full')
    args=ap.parse_args()
    main(args.workers,args.stage)
