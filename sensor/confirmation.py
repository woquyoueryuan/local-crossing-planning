"""Fresh reciprocal-match follow-up. Protocol in confirmation.md."""
import sys,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import design
import analyze as audit
import pandas as pd
import numpy as np
SEEDS=range(490000,490064)
def report(root,tags):
    audit.SEEDS=SEEDS
    audit.RANDOM_SEED=490064
    reader=pd.read_csv(root/'confirmation.csv',float_precision='round_trip')
    arms=audit.validate(reader,tags,'confirmation.csv')
    weights=audit.resampling_counts()
    gates=[]
    for panel,mask in audit.panels(arms[tags[0]].index):
        if panel not in ('sensor','overall'):continue
        g,c=[arms[tag].loc[mask] for tag in tags]
        print(panel)
        print(pd.DataFrame([audit.summary(panel,k,frame) for k,frame in [('G',g),('C',c)]])
              [['tag','n','near50','contact50','goal','delivered','jerk','speed']].to_string(index=False))
        paired=pd.DataFrame(audit.paired(panel,'G',c,g,weights)).set_index('endpoint')
        print(paired.loc[['near50','contact50','goal','delivered','jerk','speed'],
                         ['delta','lo95','hi95','C_higher','C_lower']].to_string())
        if panel=='overall':
            counts=(c.near50-g.near50).groupby(level=0).sum()
            p=audit.sign_flip(counts)
            print('Overall near sign flip',p)
            gates.extend([p<.05,paired.at['near50','delta']<0])
        gates.extend([paired.at['contact50','delta']<=0,paired.at['goal','delta']>=0,
                      paired.at['delivered','delta']>=0,paired.at['goal','lo95']>-.05,
                      paired.at['delivered','lo95']>-.02])
    print('Joint follow-up criteria met',all(gates))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    root=HERE.parent/'results/sensor' if args.rerun else HERE
    choices,_=design.lock(root)
    tags=[choices['G'],'C'+choices['G'][1:]]
    if args.rerun:
        import simulate as sim
        sim.prepare()
        sim.panel('confirmation',tags,SEEDS,args.workers)
    report(root,tags)
