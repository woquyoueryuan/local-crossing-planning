"""Fixed service floors and independent selection for G and C."""
from pathlib import Path
import json
from itertools import product
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
CAL=list(range(486000,486016))
TEST=list(range(487000,487064))
CONFIGS=[f'{m}_{r}_200_135_17_F' for m in ('G','C') for r in (135,155,175)]
SCENES=('highway_cutin','onramp_merge','braking_wave')
SHIFTS=('shift_behavioral','shift_multimodal','shift_sensor')

def select(d):
    expected=list(product(CAL,SCENES,SHIFTS,CONFIGS))
    assert list(d[['seed','scenario','shift','tag']].itertuples(index=False,name=None))==expected
    choices={}
    stats=[]
    for method in ('G','C'):
        scores=[]
        for tag in CONFIGS:
            if tag[0]!=method:continue
            all_data=d[d.tag==tag]
            sensor=all_data[all_data['shift']==SHIFTS[-1]]
            assert len(all_data)==144 and len(sensor)==48
            row=dict(tag=tag)
            for label,a in [('',all_data),('s',sensor)]:
                row.update({label+k:v for k,v in dict(N=int(a.near50.sum()),K=int(a.contact50.sum()),
                    H=int(a.goal.sum()),D=float(a.delivered.mean()),J=float(a.jerk.mean())).items()})
            loss=sum(max(.89-a.delivered.mean(),0)+max(.60-a.goal.mean(),0) for a in [all_data,sensor])
            risk=row['N']+2*row['K']+3*(row['sN']+2*row['sK'])
            row.update(shortfall=loss,score=risk)
            stats.append(row)
            scores.append((loss,risk,row['K'],row['sK'],-row['H'],-row['D'],row['J'],tag))
        choices[method]=min(scores)[-1]
    if choices['C'][1:]!=choices['G'][1:]:
        choices['Gmatch']='G'+choices['C'][1:]
    return choices,pd.DataFrame(stats)

def lock(root,write=False):
    data=pd.read_csv(root/'calibration.csv',float_precision='round_trip')
    choices,table=select(data)
    file=root/'selection.json'
    if write and not file.exists():
        table.to_csv(root/'selection.csv',index=False)
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(choices,indent=2)+'\n')
        tmp.replace(file)
    assert json.loads(file.read_text())==choices
    pd.testing.assert_frame_equal(pd.read_csv(root/'selection.csv'),table,check_exact=False,atol=1e-10,rtol=1e-10)
    return choices,table

def run(which,workers):
    from simulate import OUT,panel
    if which=='calibration':
        panel('calibration',CONFIGS,CAL,workers)
        tags,table=lock(OUT,True)
        print(table.to_string(index=False),flush=True)
        print('Locked',tags,flush=True)
    elif which=='test':
        tags,_=lock(OUT)
        data=panel('test_raw',list(tags.values()),TEST,workers)
        data.tag=data.tag.map({tag:k for k,tag in tags.items()})
        assert not data.tag.isna().any()
        target=OUT/'test.csv'
        data.to_csv(target.with_suffix('.tmp'),index=False)
        target.with_suffix('.tmp').replace(target)
    else:raise ValueError(which)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    tags,table=lock(HERE.parent/'results/sensor' if args.rerun else HERE)
    print(table.to_string(index=False))
    print(tags)
