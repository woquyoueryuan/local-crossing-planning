"""Paired bootstrap estimates. No missing directional gap is replaced by zero."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/'results/review_gap'
N = 10000
SEED = 27037
METRICS = ['initial_rear_m','initial_front_m','rear_m','front_m','contact','near','goal',
           'lateral_m','jerk','progress','rear_deficit_m','front_deficit_m','brake_mps',
           'brake_full_mps','background_contact','rear_contact','front_contact','outside',
           'posthoc_025','posthoc_100']
GROUPS = ('compatible','cruise_limited','opposed')


def resample(pairs,source):
    keys = ['panel','recording','block'] if source=='replay' else ['seed']
    units = pairs.groupby(keys).ngroup().to_numpy()
    count = units.max()+1
    assert count == (167 if source=='replay' else 64)
    blocks = pairs.assign(uid=units).drop_duplicates('uid')
    strata = blocks.groupby(['panel','recording']) if source=='replay' else [(0,blocks)]
    rng = np.random.default_rng(SEED)
    w = np.zeros((N,count))
    for _,recording in strata:
        n = len(recording)
        w[:,sorted(recording.uid)] = rng.multinomial(n,np.ones(n)/n,size=N)
    assert np.all(w.sum(1)==count)
    return w,units


def cuts(p,source):
    yield 'all',np.ones(len(p),dtype=bool)
    for em in (0,1):
        yield f'empty={em}',p['empty']==em
        for group in GROUPS:
            yield f'empty={em}/{group}',(p['empty']==em)&(p.group==group)
    for group in GROUPS:
        yield group,p.group==group
    if source=='pressure':
        for lanes in (1,2):
            yield f'posthoc_lanes={lanes}',p.lanes==lanes
            for braking in (0,1):
                yield f'lanes={lanes}/braking={braking}',(p.lanes==lanes)&(p.braking==braking)
    else:
        for site in p.panel.unique():
            yield site,p.panel==site


def analyze(source):
    pairs = pd.read_csv(OUT/f'{source}_pairs.csv',float_precision='round_trip')
    if source=='pressure':
        raw = pd.read_csv(OUT/'pressure.csv',float_precision='round_trip')
        keys = ['seed','lanes','braking']
        for arm in ('Slot','NoRear'):
            gap = raw[raw.method==arm].set_index(keys).loc[pairs.set_index(keys).index,'min_clearance']
            np.testing.assert_array_equal(gap.to_numpy()<.5,pairs[arm.lower()+'_near'])
            for tag,threshold in [('025',.25),('100',1.)]:
                pairs[arm.lower()+'_posthoc_'+tag] = (gap.to_numpy()<threshold).astype(int)
    w,units = resample(pairs,source)
    rows = []
    for label,mask in cuts(pairs,source):
        subset = pairs[mask]
        base = dict(stratum=label,starts=len(subset),blocks=len(np.unique(units[mask])),
                    empty=subset['empty'].sum(),negative_D=subset.negative_D.sum(),
                    guide=subset.guide_changed.sum(),first=subset.first_changed.sum(),
                    ever=subset.ever_changed.sum(),divergent_lengths=(subset.slot_terminal_step!=subset.norear_terminal_step).sum())
        for metric in METRICS:
            if 'slot_'+metric not in pairs:
                continue
            a,b = (pairs[arm+'_'+metric].to_numpy() for arm in ('slot','norear'))
            valid = np.isfinite(a)&np.isfinite(b)&mask
            entry = dict(**base,metric=metric,paired=valid.sum(),
                         slot_missing=int((~np.isfinite(a)&mask).sum()),
                         norear_missing=int((~np.isfinite(b)&mask).sum()),
                         paired_blocks=len(np.unique(units[valid])))
            if valid.any():
                x,y = a[valid],b[valid]
                d = x-y
                entry.update(slot=x.mean(),norear=y.mean(),delta=d.mean(),median=np.median(d),
                             slot_sum=x.sum(),norear_sum=y.sum(),lower_count=(d< -1.e-8).sum(),
                             higher_count=(d>1.e-8).sum(),draws=0)
                if np.ptp(d)>1.e-12:
                    _,pos = np.unique(units[valid],return_inverse=True)
                    totals = np.column_stack([np.bincount(pos,weights=d),np.bincount(pos)])
                    numerator,denominator = (w[:,np.unique(units[valid])]@totals).T
                    good = denominator>0
                    lo,hi = np.percentile(numerator[good]/denominator[good],[2.5,97.5])
                    entry.update(lower=lo,upper=hi,draws=good.sum())
            rows.append(entry)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT/f'{source}_summary.csv',index=False)
    compact = summary[summary.stratum=='all']
    by_state = summary[summary.stratum.str.contains('empty=.*?/') & (summary.metric=='rear_m')]
    print(source,compact[['metric','paired','slot_missing','norear_missing','slot','norear','delta','lower',
                         'upper','lower_count','higher_count']].round(6).to_string(index=False),sep='\n')
    print(by_state[['stratum','starts','blocks','negative_D','guide','first','ever','paired','delta']].round(6).to_string(index=False))


if __name__=='__main__':
    analyze('pressure')
