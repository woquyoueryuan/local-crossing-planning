"""One-component sensor ablations and crossing transfer of the locked settings."""
from pathlib import Path
import argparse,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import simulate as sim
from simulate import pd,np,rev,OUT,SH,SC,ROOT,ct
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from design import lock,TEST
from command import ENV
import crossing
import policy

def ablations(tags,workers):
    fields=tags['C'].split('_')
    variants={'Craw':'_'.join(fields[:5]+['U']),
              'Cplain':'_'.join(fields[:3]+['0','0','F'])}
    df=sim.panel('components',list(variants.values()),TEST,workers,shifts=[SH[2]])
    df.tag=df.tag.map({v:k for k,v in variants.items()})
    assert df.tag.notna().all()
    df.to_csv(OUT/'ablation.csv',index=False)

def diagnose(root):
    df=pd.read_csv(root/'ablation.csv')
    key=['seed','scenario','shift']
    assert list(df[key+['tag']].itertuples(index=False,name=None))==list(
        product(TEST,SC,[SH[2]],['Craw','Cplain']))
    assert df.active[df.tag=='Craw'].eq(0).all()
    test=pd.read_csv(root/'test.csv')
    df=pd.concat([test.loc[(test.tag=='C') & (test['shift']==SH[2])],df])
    check(df)
    print(df.groupby('tag').agg(n=('goal','size'),N=('near50','sum'),K=('contact50','sum'),
           H=('goal','sum'),D=('delivered','mean'),V=('speed','mean'),J=('jerk','mean'),
           activated=('active','sum'),steps=('steps','sum')).to_string())
    intervals(df,'tag',key,'C',['Craw','Cplain'],487064)

def check(df):
    assert (df.near50==(df.min50<.5)).all() and (df.contact50==(df.min50<=1e-4)).all()
    assert (df.min50<=df.min_clearance+1e-7).all() and (df.steps<=160).all()
    assert (df.goal==((df.delivered>=.6) & (df.lateral<=1.))).all() if 'lateral' in df else True
    assert np.isfinite(df[['near50','contact50','goal','delivered','jerk']]).all().all()

def intervals(df,col,key,a,others,seed,extra=()):
    draws=np.random.default_rng(seed).integers(0,df.seed.nunique(),(10000,df.seed.nunique()))
    for field in ['near50','contact50','goal','delivered','jerk',*extra]:
        piv=df.pivot(index=key,columns=col,values=field)
        assert piv.notna().all().all()
        for b in others:
            x=(piv[a]-piv[b]).groupby(level='seed').mean().to_numpy()
            q=np.quantile(x[draws].mean(axis=1),[.025,.975])
            print(f'{a}-{b} {field} {x.mean():+.7f} [{q[0]:+.7f},{q[1]:+.7f}]')

def crossing_keys():
    for panel in ['reactive','passive']:
        yield from product([panel],range(469000,469024),['nominal',SH[2]],['G','C'])
    yield from product(['layout'],range(469100,469116),SH,['G','C'])

def transfer(tags,workers):
    sim.OUT.mkdir(exist_ok=True,parents=True)
    crossing.libs={k:sim.compile_arm(tags[k]) for k in ('G','C')}
    rev.Planner4Rev=policy.planner_class(sim.BASE)
    rows=[]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork'),
            initializer=rev._init_worker,initargs=(str(crossing.libs['C']),)) as pool:
        for r in pool.map(crossing.drive,crossing_keys(),chunksize=1):
            rows.append(r)
            if len(rows)%36==0:print(len(rows),'of 288 crossing drives',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'transfer.csv',index=False)

def compare_crossings(root):
    new=pd.read_csv(root/'transfer.csv')
    assert list(new[crossing.KEY].itertuples(index=False,name=None))==list(crossing_keys())
    base=pd.read_csv(ROOT/'common_time/crossing.csv')
    base=base.loc[base.method=='Static'].copy()
    base.method='G0'
    full=pd.concat([base,new])
    assert len(full)==432
    check(full)
    print(full.groupby(['panel','method']).agg(n=('goal','size'),N=('near50','sum'),K=('contact50','sum'),
        P=('pass_ok','sum'),T=('pass_time','mean'),H=('goal','sum'),D=('delivered','mean'),
        J=('jerk','mean')).to_string())
    for name,d in full.groupby('panel'):
        print(name)
        intervals(d,'method',['seed','shift'],'C',['G0','G'],469124,['pass_ok','pass_time'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['ablation','transfer'])
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rerun',action='store_true')
    parser.add_argument('--simulate-only',action='store_true',help='Prepare results before the main table is ready')
    args=parser.parse_args()
    folder=OUT if args.rerun else HERE
    choices,_=lock(folder)
    if args.rerun:
        sim.prepare()
        (ablations if args.mode=='ablation' else transfer)(choices,args.workers)
    if not args.simulate_only:
        (diagnose if args.mode=='ablation' else compare_crossings)(folder)
