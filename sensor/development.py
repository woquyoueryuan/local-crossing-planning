"""Reproduce exploratory runs on the previous sensor roster. No selection."""
from itertools import product
import argparse
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import simulate as sim

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    batches=[['C_120_125_0_0_F','C_130_150_80_14_F','C_150_125_140_20_F'],
             ['C_155_220_135_17_F','C_175_200_135_17_F']]
    seeds=range(468000,468016)
    if args.rerun:
        sim.prepare()
        runs=[sim.panel('dev'+str(i),tags,seeds,args.workers,shifts=[sim.SH[-1]])
              for i,tags in enumerate(batches,1)]
        sim.pd.concat(runs).to_csv(sim.OUT/'development.csv',index=False)
    data=sim.pd.read_csv((sim.OUT if args.rerun else HERE)/'development.csv')
    assert list(data[['seed','scenario','shift','tag']].itertuples(index=False,name=None))==[
        row for batch in batches for row in product(seeds,sim.SC,[sim.SH[-1]],batch)]
    assert (data.near50==(data.min50<.5)).all() and (data.contact50==(data.min50<=1e-4)).all()
    print(data.groupby(['tag','shift']).agg(N=('near50','sum'),K=('contact50','sum'),H=('goal','sum'),
          D=('delivered','mean'),J=('jerk','mean'),active=('active','sum')).to_string())

if __name__=='__main__': main()
