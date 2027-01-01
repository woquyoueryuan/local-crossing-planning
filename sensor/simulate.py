"""Synthetic 10 Hz feedback, 50 Hz off-policy outcome reconstruction."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import argparse,hashlib,json,time,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from itertools import product
from multiprocessing import get_context
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'common_time'),str(ROOT)]
import run as ct
from run import SC,SH,rev,pd,np,torch,Capture,measure
OUT=ROOT/'results/sensor'
OLD={'G0':('Static',2),'C0':('Swept',1)}
BASE=rev.Planner4Rev

def compile_arm(tag):
    if tag in OLD:
        ct.OUT.mkdir(parents=True,exist_ok=True)
        return ct.build(OLD[tag])
    import policy
    return policy.build(tag,OUT,ROOT)

def init():
    rev._init_worker(str(next(iter(LIBS.values()))))
    if set(LIBS)-set(OLD):
        import policy
        global MODEL
        MODEL=policy.planner_class(BASE)

def run_one(job):
    i,scene,shift,tag=job
    rev.Planner4Rev=BASE if tag in OLD else MODEL
    rec=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope',scene,shift,i,None,None,Capture,LIBS[tag])
    env=Capture.instance
    t,f,err=measure(env)
    assert abs(t-rec['min_clearance'])<1e-7 and err<1e-7 and f<=t+1e-10
    lateral=abs(env.ego_history[-1][1]-env.cfg.ego_target_y)
    assert rec['goal']==int(rec['delivered']>=.6 and lateral<=1)
    row=dict(tag=tag,seed=i,scenario=scene,shift=shift,min50=f,near50=int(f<.5),contact50=int(f<=1.e-4),
             lateral=lateral,**{k:rec[k] for k in ct.FIELDS+('speed','progress_ratio','lat_jerk','peak_offset')})
    for k in ('active','returned','samples'):
        row[k]=0 if tag in OLD else int(getattr(rev.Planner4Rev.last,k))
    return row

def panel(name,arms,seeds,workers,shifts=SH,scenes=SC):
    global LIBS
    start=time.monotonic()
    jobs=list(product(seeds,scenes,shifts,arms))
    OUT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=min(workers,4)) as p:
        LIBS=dict(zip(arms,p.map(compile_arm,arms)))
    files=[Path(__file__),ROOT/'common_time/run.py',ROOT/'common_time/common_time.h',
           ROOT/'mac_cbf/branch_rollout.cpp',ROOT/'mac_cbf/slot4.cpp',ROOT/'scripts/grid.py',
           ROOT/'scripts/run_tits_revision_experiments.py',ROOT/'results/revised/predictor.pt',
           ROOT/'results/revised/references.npz']
    if set(arms)-set(OLD):files.append(HERE/'policy.py')
    key=hashlib.sha256(repr(jobs).encode()+b''.join(p.read_bytes() for p in files)).hexdigest()
    folder=OUT/(name+'_'+key[:16])
    folder.mkdir(exist_ok=True)
    def path(i):return folder/(str(i)+'.json')
    todo=[i for i in range(len(jobs)) if not path(i).is_file()]
    with ProcessPoolExecutor(workers,mp_context=get_context('fork'),initializer=init) as p:
        for j,(i,r) in enumerate(zip(todo,p.map(run_one,[jobs[i] for i in todo],chunksize=1)),1):
            tmp=path(i).with_suffix('.tmp')
            tmp.write_text(json.dumps(r,allow_nan=False))
            tmp.replace(path(i))
            if j==1 or j%36==0 or j==len(todo):
                print(name,len(jobs)-len(todo)+j,'/',len(jobs),round(time.monotonic()-start,1),flush=True)
    data=pd.DataFrame(json.loads(path(i).read_text()) for i in range(len(jobs)))
    assert list(data[['seed','scenario','shift','tag']].itertuples(index=False,name=None))==jobs
    dest=OUT/(name+'.csv')
    data.to_csv(dest.with_suffix('.tmp'),index=False)
    dest.with_suffix('.tmp').replace(dest)
    return data

def prepare():
    ct.run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('panel',choices=['references','calibration','test'])
    args=p.parse_args()
    prepare()
    if args.panel=='references':
        panel('references',list(OLD),range(487000,487064),args.workers)
    else:
        import design
        design.run(args.panel,args.workers)
