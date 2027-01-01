"""Exclusion of static or axiswise convex penalties by exact witness checks."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'results/common_time'
W=[1750-31*k for k in range(1,36)]
GAMMA=np.array(W)/1750.
EPS=1.e-6

def integerize(data):
    """All input entries are binary64. Use a common positive integer scale."""
    ratios=[[float(x).as_integer_ratio() for x in row] for row in data]
    den=max(d for row in ratios for _,d in row)
    return [[a*(den//d) for a,d in row] for row in ratios],den

def verified(target,rivals,mass):
    """Check the proposed separating mixture with Python arbitrary precision integers."""
    assert len(rivals)==len(mass) and all(q>0 for q in mass)
    vals,scale=integerize([target,*rivals])
    z=vals[0]
    count=sum(mass)
    if (z[0]*count-sum(q*y[0] for q,y in zip(mass,vals[1:])))*10**6<=count*scale:
        return False
    def curve(row,t):
        return sum(w*(t-v) for v,w in zip(row[1:],W) if v<t)
    for t in set(z[1:]+[3*scale]):
        if sum(q*curve(y,t) for q,y in zip(mass,vals[1:]))>count*curve(z,t):
            return False
    return True

def exclude(z,all_rivals,proof):
    def record(rivals,mass):
        proof.append([z.tolist(),[r.tolist() for r in rivals],mass])
        return len(mass)

    # At the first target knot the target curve vanishes.
    rivals=all_rivals[all_rivals[:,1:].min(axis=1)>=min(z[1:])]
    if not len(rivals) or rivals[:,0].min()>=z[0]-EPS:return 0
    t=np.unique(np.r_[z[1:],3.])
    def loss(rows):
        return np.maximum(t[:,None,None]-rows[None,:,1:],0.)@GAMMA
    d=loss(rivals)-loss(z[None,:])
    single=np.nonzero((d.max(axis=0)<=1e-10)&(rivals[:,0]<z[0]-EPS))[0]
    for j in single:
        if verified(z,[rivals[j]],[1]):return record([rivals[j]],[1])
    if len(rivals)<2 or (d.min(axis=1)>1.e-10).any():return 0
    # Search in floating point, then check all inequalities at the original knots.
    # A failed witness is left unresolved, never counted as proof of attainability.
    delta=rivals[:,0]-z[0]
    for cushion in (1.e-7,0.):
        rhs=np.where(d.min(axis=1)<-1.e-6,-cushion,0.)
        result=linprog(delta,A_ub=d,b_ub=rhs,A_eq=np.ones((1,len(delta))),
                       b_eq=[1.],method='highs',options={'primal_feasibility_tolerance':1.e-9})
        if not result.success or result.fun>=-EPS:continue
        mass=np.rint(result.x*2**48).astype(np.int64)
        which=np.nonzero(mass>0)[0]
        if len(which) and verified(z,rivals[which],list(map(int,mass[which]))):
            return record(rivals[which],list(map(int,mass[which])))
    return 0

def test(rows,column,proof):
    # The winning command may have many continuations. Exclude every one.
    data=np.column_stack((rows[:,0],rows[:,column:column+35]))
    mask=rows[:,1].astype(bool)
    assert data.shape==(len(mask),36) and np.isfinite(data).all() and data[:,1:].max()<=3.
    candidates=np.unique(data[mask],axis=0)
    others=np.unique(data[~mask],axis=0)
    order=np.argsort(candidates[:,0]+125.*(np.maximum(1.2-candidates[:,1:],0.)**2@GAMMA))
    support=0
    for z in candidates[order]:
        n=exclude(z,others,proof)
        if not n:return 0
        support=max(support,n)
    return support

def solve(index):
    out=[]
    with np.load(OUT/'alternatives'/f'episode_{index:03d}.npz',allow_pickle=False) as f:
        for tick in sorted(f.files,key=int):
            rows=f[tick]
            for method,flag,col in [('Static',2,5),('Dynamic',3,40)]:
                if rows[0,flag]:
                    proof=[]
                    n=test(rows,col,proof)
                    if n:
                        import json
                        path=OUT/'proofs'/f'{index}_{tick}_{method}.json'
                        path.write_text(json.dumps(proof,separators=(',',':'),allow_nan=False))
                    out.append(dict(episode=index,tick=int(tick),method=method,excluded=int(n>0),support=n))
    return out

def report(df,cmd):
    assert not df.duplicated(['episode','tick','method']).any()
    assert set(df.method)=={'Static','Dynamic'}
    assert (df.excluded==(df.support>0)).all()
    for method,key in [('Static','different_static'),('Dynamic','different_dynamic')]:
        group=df[df.method==method]
        sizes=group.groupby('episode').size().reindex(cmd.index,fill_value=0)
        assert np.array_equal(sizes,cmd[key])
    assert (df.tick>=0).all() and (df.tick<cmd.ticks.to_numpy()[df.episode.to_numpy()]).all()
    a=df.assign(panel=cmd.panel.to_numpy()[df.episode.to_numpy()],mixed=(df.support>1).astype(int))
    for keys in [['method','panel'],['method']]:
        print(a.groupby(keys).agg(disagree=('excluded','size'),excluded=('excluded','sum'),
            mixed=('mixed','sum'),max_support=('support','max')).to_string())
    for m,g in a[a.excluded==1].groupby('method'):
        print(m,'excluded in',g.episode.nunique(),'drives')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    cmd=pd.read_csv(HERE/'commands.csv')
    if args.rerun:
        (OUT/'proofs').mkdir(exist_ok=True,parents=True)
        ids=[i for i,r in cmd.iterrows() if r.different_static+r.different_dynamic>0]
        data=[]
        with ProcessPoolExecutor(args.workers) as pool:
            for i,part in enumerate(pool.map(solve,ids),1):
                data.extend(part)
                if i%20==0:print(i,'of',len(ids),flush=True)
        df=pd.DataFrame(data)
        report(df,cmd)
        df.to_csv(OUT/'inverse.csv',index=False)
        with (OUT/'witnesses.jsonl').open('w') as f:
            for r in df[df.excluded==1].itertuples():
                name=f'{r.episode}_{r.tick}_{r.method}'
                f.write('["'+name+'",'+(OUT/'proofs'/(name+'.json')).read_text()+']\n')
    else:
        report(pd.read_csv(HERE/'inverse.csv'),cmd)
