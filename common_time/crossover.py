"""Exploratory completion of the three-by-two table after viewing the primary result."""
from pathlib import Path
import sys
import argparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run
from run import OUT,torch,pd,np,rev,ProcessPoolExecutor,get_context
from itertools import product
import time

extra=[('Static',1),('Swept',2)]
def drive(workers):
    run.START=time.monotonic()
    run.run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    run.LIBS={pair:run.build(pair) for pair in extra}
    with ProcessPoolExecutor(workers,mp_context=get_context('fork'),initializer=rev._init_worker,
            initargs=(str(run.LIBS[('Static',1)]),)) as pool:
        run.panel(pool,'crossover',range(468000,468032),extra)

def report(folder):
    key=['seed','scenario','shift','method','setting']
    full=pd.concat([pd.read_csv(folder/(x+'.csv')) for x in ['eval','matched','crossover']])
    assert set(full[key].itertuples(index=False,name=None))==set(product(
        range(468000,468032),run.SC,run.SH,run.ARMS,(1,2))) and len(full)==1728
    assert not full.isna().any().any()
    assert (full.near50==(full.min50<.5)).all() and (full.contact50==(full.min50<=1e-4)).all()
    assert (full.reconstruction_error<1.e-7).all()
    for k,d in full.groupby('setting'):
        onset,weight=run.GRID[k]
        assert (d.onset==onset).all() and (d.weight==weight).all()
    print(full.groupby(['method','setting']).agg(N=('near50','sum'),K=('contact50','sum'),
        H=('goal','sum'),D=('delivered','mean'),J=('jerk','mean'),N10=('near','sum'),
        K10=('collided','sum')).to_string())
    draws=np.random.default_rng(468032).integers(0,32,(10000,32))
    for field in ['near50','contact50','goal','delivered','jerk']:
        piv=full.pivot(index=key[:3],columns=key[3:],values=field)
        for k,m in [(1,'Dynamic'),(1,'Static'),(2,'Static'),(2,'Dynamic'),(1,'Swept')]:
            diff=piv['Swept',k]-piv[m,2 if m=='Swept' else k]
            per=diff.groupby(level='seed').mean().to_numpy()
            low,high=np.quantile(per[draws].mean(axis=1),[.025,.975])
            print(field,'C',k,'minus',m,2 if m=='Swept' else k,
                  '%.7f [%.7f,%.7f]'%(diff.mean(),low,high),int((diff>0).sum()),int((diff<0).sum()))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=1)
    ap.add_argument('--rerun',action='store_true')
    args=ap.parse_args()
    if args.rerun:drive(args.workers)
    report(OUT if args.rerun else HERE)
