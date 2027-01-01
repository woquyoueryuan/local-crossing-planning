"""Replay the command audit and export alternatives only at disagreement states."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from command import routine,build_shadow,init,schedule,trial,rev,pd,ct
from run import torch,np,OUT,patch,get_context,ProcessPoolExecutor
import argparse

def augment(src):
    src=patch(src,'struct Verdict {','struct Verdict {\n  double base=0.,gs[35]={},ms[35]={};')
    src=patch(src,'z.lower+=weight*125.', '''z.gs[k]=min(3.,static_gap);
            z.ms[k]=min(3.,old_margin);
            z.base+=.75*sq(max(0.,p.v-vstar));
            z.lower+=weight*125.''')
    src='''
static thread_local double alternatives[768][75];
static thread_local int n_rows=0;
extern "C" int copy_alternatives(double *dest){
    for(int j=0;j<n_rows;++j)
        for(int k=0;k<75;++k)dest[75*j+k]=alternatives[j][k];
    return n_rows;
}
'''+src
    line='out[0]=best.cmd.a;out[1]=best.cmd.z;'
    return patch(src,line,'''
    n_rows=0;
    if(!same(*lo,best) || !same(*hi,best)){
        for(int i=0;i<used;++i){
            const Verdict &z=pool[i];
            if(!eligible(z)) continue;
            double *r=alternatives[n_rows++];
            r[0]=z.cost+z.base;
            r[1]=same(z,best);
            r[2]=!same(*lo,best);
            r[3]=!same(*hi,best);
            r[4]=z.index;
            for(int k=0;k<35;++k){r[5+k]=z.gs[k];r[40+k]=z.ms[k];}
        }
    }
    '''+line)

def setup(lib):
    global getter
    init(lib)
    getter=ct.CDLL(str(lib)).copy_alternatives
    getter.argtypes=[ct.POINTER(ct.c_double)]
    getter.restype=ct.c_int
    plan=rev.Planner4Rev.plan
    def record(self,*args,**kwargs):
        result=plan(self,*args,**kwargs)
        n=getter(buffer.ctypes.data_as(ct.POINTER(ct.c_double)))
        if n:
            assert n<=768 and 0<buffer[:n,1].sum()<n
            alternatives[str(len(trace))]=buffer[:n].copy()
        trace.append(n)
        return result
    rev.Planner4Rev.plan=record

buffer=np.empty((768,75))
alternatives={}
trace=[]

def replay(idx):
    trace.clear()
    alternatives.clear()
    row=records.iloc[idx]
    out=trial(jobs[idx])
    assert out['ticks']==len(trace)
    for key,v in out.items():
        if isinstance(v,str):assert row[key]==v
        else:assert np.isclose(row[key],v,atol=1e-8,rtol=1e-8),(idx,key,v,row[key])
    for k,key in [(2,'different_static'),(3,'different_dynamic')]:
        assert sum(a[0,k] for a in alternatives.values())==row[key]
    file=FOLDER/f'episode_{idx:03d}.npz'
    tmp=file.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**alternatives)
    tmp.replace(file)
    return len(alternatives)

FOLDER=OUT/'alternatives'
jobs=list(schedule())
records=pd.read_csv(HERE/'commands.csv')
def subset():
    return [i for i,r in records.iterrows() if r.different_static+r.different_dynamic>0]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    routine.run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    FOLDER.mkdir(exist_ok=True,parents=True)
    ids=subset()
    assert len(ids)==272
    with ProcessPoolExecutor(args.workers,mp_context=get_context('fork'),
                             initializer=setup,initargs=(build_shadow(augment),)) as pool:
        for j,n in enumerate(pool.map(replay,ids),1):
            if j%20==0 or j in (1,len(ids)):print(j,'of',len(ids),flush=True)
