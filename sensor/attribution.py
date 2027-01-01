"""Symmetric two-factor decomposition and dense-contact sensitivity.

The locked comparison uses the original 10 Hz service outcomes. This
secondary analysis additionally zeros progress and goal after any 50 Hz
contact on the executed prefix. It never changes the controller or the
termination time. All differences refer to paired closed-loop outcomes.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import analyze as audit
from design import lock

def read_arms(folder):
    tags,_=lock(folder)
    def read(name,arms):
        return audit.validate(pd.read_csv(folder/(name+'.csv'),float_precision='round_trip'),arms,name)
    ref=read('references',['G0','C0'])
    data=read('test',list(tags))
    if 'Gmatch' not in tags:
        raise ValueError('This analysis requires two distinct selected onsets.')
    tag='C'+tags['G'][1:]
    cross=read('crossover',[tag])
    return dict(old=ref['G0'],Ga=data['G'],Gb=data['Gmatch'],Ca=cross[tag],Cb=data['C'])

def decompose(arms):
    weights=audit.resampling_counts()
    rows=[]
    for d in arms.values():
        d['D_dense']=d.delivered*(1-d.contact50)
        d['H_dense']=d.goal*(1-d.contact50)
    fields=['near50','contact50','delivered','goal','speed','jerk','D_dense','H_dense']
    for panel,mask in audit.panels(arms['Cb'].index):
        if panel not in ('sensor','overall'):continue
        A={k:d.loc[mask,fields].groupby(level='seed').mean() for k,d in arms.items()}
        base=A['Ga']-A['old']
        geometry=((A['Ca']-A['Ga'])+(A['Cb']-A['Gb']))/2
        onset=((A['Cb']-A['Ca'])+(A['Gb']-A['Ga']))/2
        total=A['Cb']-A['old']
        np.testing.assert_allclose(base+geometry+onset,total,atol=1e-12,rtol=0)
        for name,effect in [('updated_static_minus_original',base),('geometry',geometry),
                            ('onset',onset),('selected_C_minus_selected_G',geometry+onset),
                            ('selected_C_minus_original_G',total)]:
            draws=np.einsum('bs,sm->bm',weights,effect.to_numpy())
            lower,upper=np.quantile(draws,[.025,.975],axis=0)
            for j,k in enumerate(fields):
                rows.append(dict(panel=panel,effect=name,endpoint=k,delta=effect[k].mean(),
                                 lo95=lower[j],hi95=upper[j]))
    return pd.DataFrame(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    arms=read_arms(HERE.parent/'results/sensor' if args.rerun else HERE)
    table=decompose(arms)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        table.to_csv(args.out,index=False)
    print(table.to_string(index=False))
