"""Exploratory reciprocal match after selection. No change to test criteria."""
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from design import lock,TEST
import analyze as audit
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--simulate-only',action='store_true')
    args=p.parse_args()
    folder=HERE.parent/'results/sensor' if args.rerun else HERE
    tags,_=lock(folder)
    if 'Gmatch' not in tags:
        print('No second matched setting needed.')
        return
    tag='C'+tags['G'][1:]
    if args.rerun:
        import simulate as sim
        sim.prepare()
        sim.panel('crossover',[tag],TEST,args.workers)
    if args.simulate_only: return
    read=lambda name: pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')
    extra=audit.validate(read('crossover'),[tag],'crossover.csv')[tag]
    arms=audit.validate(read('test'),['G','C','Gmatch'],'test.csv')
    weights=audit.resampling_counts()
    for panel,mask in audit.panels(extra.index):
        if panel not in ('overall','sensor'):continue
        for a,b,setting in [(extra,arms['G'],tag),(arms['C'],arms['Gmatch'],tags['C'])]:
            print(panel,setting)
            print(pd.DataFrame([audit.summary(panel,k,t.loc[mask]) for k,t in [('C',a),('G',b)]])
                  [['tag','n','near50','contact50','goal','delivered','jerk','speed']].to_string(index=False))
            pairs=pd.DataFrame(audit.paired(panel,'G',a.loc[mask],b.loc[mask],weights))
            print(pairs.loc[pairs.endpoint.isin(['near50','contact50','goal','delivered','jerk']),
                  ['endpoint','delta','lo95','hi95']].to_string(index=False))

if __name__=='__main__':main()
