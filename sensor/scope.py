"""Exploratory first-observation routing on fresh seeds after crossing transfer.

Only the first median headings enter the routing rule. The first branch
remains fixed. Multiple crossing variants and disturbances share seeds.
"""
import sys, math, argparse
from pathlib import Path
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import simulate as sim
from simulate import rev,pd,np,SC,SH,OUT
from command import ENV
from design import lock
import policy

SEEDS=range(489000,489012)
KEY=['seed','panel','scenario','shift']
def roster():
    for seed in SEEDS:
        for scene,shift in product(SC,SH):
            yield seed,'noncross',scene,shift
        for panel in ('reactive','passive','layout'):
            for shift in SH if panel=='layout' else ('nominal',SH[-1]):
                yield seed,panel,'intersection_cross',shift

class Routed:
    def __init__(self,geom,method,library):
        self.geom,self.method=geom,method
        self.model=None
        Routed.latest=self
    def plan(self,state,obs,*args):
        if self.model is None:
            self.transverse=any(abs(math.sin(float(z[3])))>.5 for z in obs.values())
            self.selected='G0' if self.transverse else 'C'
            factory=sim.BASE if self.transverse else updated
            self.model=factory(self.geom,self.method,libs[self.selected])
        return self.model.plan(state,obs,*args)

def drive(key):
    seed,panel,scene,shift=key
    rows=[]
    for arm in ['G0','Scope']:
        class Record(ENV[panel]):
            def __init__(self,cfg):
                super().__init__(cfg)
                self.commands=[]
                Record.env=self
            def step(self,u):
                self.commands.append(u.copy())
                return super().step(u)
        rev.Planner4Rev=sim.BASE if arm=='G0' else Routed
        d=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope',scene,shift,seed,None,None,Record,libs['G0'])
        ten,dense,err=sim.measure(Record.env)
        assert abs(ten-d['min_clearance'])<1e-7 and dense<=ten+1e-9 and err<1e-7
        branch='G0' if arm=='G0' else Routed.latest.selected
        if arm=='G0': commands=np.array(Record.env.commands)
        same=np.array_equal(commands,Record.env.commands)
        if branch=='G0':assert same
        rows.append(dict(zip(KEY,key),arm=arm,branch=branch,same_as_reference=int(same),
                    min50=dense,near50=int(dense<.5),contact50=int(dense<=1e-4),
                    **{k:d[k] for k in sim.ct.FIELDS+('pass_time','pass_ok','speed')}))
    return rows

def simulate(choices,workers):
    global libs,updated
    sim.prepare()
    updated=policy.planner_class(sim.BASE)
    libs=dict(G0=sim.compile_arm('G0'),C=sim.compile_arm(choices['C']))
    out=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork'),
            initializer=rev._init_worker,initargs=(str(libs['G0']),)) as pool:
        for i,pair in enumerate(pool.map(drive,roster()),1):
            out.extend(pair)
            if i==1 or i%12==0:print(i,'/ 192 pairs',flush=True)
    pd.DataFrame(out).to_csv(OUT/'scope.csv',index=False)

def report(d):
    assert list(d[KEY+['arm']].itertuples(index=False,name=None))==[
        (*key,arm) for key in roster() for arm in ('G0','Scope')]
    assert (d.near50==(d.min50<.5)).all() and (d.contact50==(d.min50<=.0001)).all()
    assert (d.min50<=d.min_clearance+1e-7).all()
    assert d[d.branch=='G0'].same_as_reference.eq(1).all()
    sample=np.random.default_rng(489012).integers(0,len(SEEDS),(10000,len(SEEDS)))
    for panel,sub in [('all',d),('noncross',d[d.panel=='noncross']),('cross',d[d.panel!='noncross']),
                      ('noncross_sensor',d[(d.panel=='noncross')&(d['shift']==SH[-1])])]:
        a,b=[sub[sub.arm==t].set_index(KEY) for t in ['Scope','G0']]
        assert a.index.equals(b.index)
        print(panel,len(a),'pairs, branches',a.branch.value_counts().to_dict(),
              'identical commands',int(a.same_as_reference.sum()))
        cols=['near50','contact50','goal','delivered','jerk','speed']
        if panel=='cross':cols+=['pass_time','pass_ok']
        for k in cols:
            x=(a[k]-b[k]).groupby(level='seed').mean().to_numpy()
            lo,hi=np.quantile(x[sample].mean(axis=1),[.025,.975])
            fmt=lambda v:int(v.sum()) if k in ['near50','contact50','goal','pass_ok'] else round(v.mean(),6)
            print(k,fmt(a[k]),fmt(b[k]),f'{x.mean():+.6f} [{lo:+.6f},{hi:+.6f}]')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    folder=OUT if args.rerun else HERE
    choices,_=lock(folder)
    if args.rerun:simulate(choices,args.workers)
    report(pd.read_csv(folder/'scope.csv'))
