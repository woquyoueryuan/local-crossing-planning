"""Independent closed-loop crossing transfer at the earlier fixed setting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as routine
from run import ROOT, OUT, ARMS, SH, rev, torch, pd, np
from command import ENV
from scripts.grid import measure

KEY=['panel','seed','shift','method']


def drive(job):
    panel,seed,shift,method=job
    class Record(ENV[panel]):
        def __init__(self,cfg):
            super().__init__(cfg)
            self.commands=[]
            Record.env=self
        def step(self,u):
            self.commands.append(u.copy())
            return super().step(u)
    d=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope','intersection_cross',
                      shift,seed,None,None,Record,libs[method])
    ten,dense,err=measure(Record.env)
    assert abs(ten-d['min_clearance'])<1e-7 and dense<=ten+1e-9 and err<1e-7
    return {**dict(zip(KEY,job)),**{k:d[k] for k in routine.FIELDS+('pass_time','pass_ok')},
            'min50':dense,'contact50':int(dense<=1e-4),'near50':int(dense<.5)}


def jobs():
    yield from product(['reactive','passive'],range(469000,469024),['nominal','shift_sensor'],ARMS)
    yield from product(['layout'],range(469100,469116),SH,ARMS)


def analyze(df):
    assert list(df[KEY].itertuples(index=False,name=None))==list(jobs())
    assert (df.contact50==(df.min50<=1.e-4)).all() and (df.near50==(df.min50<.5)).all()
    print(df.groupby(['panel','method']).agg(n=('goal','size'),near=('near50','sum'),
        contact=('contact50','sum'),goals=('goal','sum'),time=('pass_time','mean'),
        passed=('pass_ok','sum'),J=('jerk','mean')).to_string())
    rng=np.random.default_rng(469124)
    for panel in ('reactive','passive','layout'):
        sub=df[df.panel==panel]
        n=sub.seed.nunique()
        sample=rng.integers(0,n,(10000,n))
        print(panel,'common-time minus reference')
        for alt in ['Static','Dynamic']:
            for field in ['near50','contact50','goal','pass_time','jerk']:
                piv=sub.pivot(index=['seed','shift'],columns='method',values=field)
                diff=piv.Swept-piv[alt]
                per=diff.groupby(level='seed').mean().to_numpy()
                assert len(per)==n
                lo,hi=np.quantile(per[sample].mean(axis=1),[.025,.975])
                print(alt,field,'%.6f [%.6f,%.6f]'%(per.mean(),lo,hi))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--rerun',action='store_true')
    args=ap.parse_args()
    routine.run_synthetic.verify()
    if args.rerun:
        OUT.mkdir(exist_ok=True,parents=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        assert routine.GRID[2]==(1.2,125)
        libs={a:routine.build((a,2)) for a in ARMS}
        with ProcessPoolExecutor(args.workers,mp_context=get_context('fork'),
                  initializer=rev._init_worker,initargs=(str(libs['Dynamic']),)) as pool:
            rows=[]
            for rec in pool.map(drive,jobs(),chunksize=2):
                rows.append(rec)
                if len(rows)%24==0:
                    print(len(rows),'of 432',flush=True)
                    pd.DataFrame(rows).to_csv(OUT/'crossing.csv',index=False)
        analyze(pd.DataFrame(rows))
    else:
        analyze(pd.read_csv(HERE/'crossing.csv'))
