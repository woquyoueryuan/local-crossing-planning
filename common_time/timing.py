"""One-thread timing, six shared starts in cyclic order including first decisions."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run import rev,torch,OUT,ARMS,SC,build,pd,run_synthetic
from command import ENV

def main():
    run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    lib={a:build((a,2)) for a in ARMS}
    rev._init_worker(str(lib['Dynamic']))
    jobs=[(s,'shift_behavioral',96000,'noncross') for s in SC]
    jobs+=[('intersection_cross','shift_behavioral',96000,'noncross')]
    jobs+=[('intersection_cross','nominal',i,'reactive') for i in (95000,95001)]
    data=[]
    for j,(scene,shift,seed,panel) in enumerate(jobs):
        for a in ARMS[j%3:]+ARMS[:j%3]:
            frames=[]
            d=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope',scene,shift,seed,None,None,
                              ENV[panel],lib[a],timing_log=frames)
            assert d['steps']==len(frames)
            for tick,total,plan,n in frames:
                data.append(dict(method=a,drive=j,tick=tick,ms=total,planning=plan))
    df=pd.DataFrame(data)
    df.to_csv(OUT/'timing.csv',index=False)
    for a in ARMS:
        d=df.loc[df.method==a,'ms']
        print(a,len(d),'median, p95, max (ms)',d.quantile([.5,.95,1.]).to_list(),
              'over 100 ms',int((d>100).sum()))

if __name__=='__main__':main()
