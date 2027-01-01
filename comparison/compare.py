"""Exploratory matched-reference analysis of crossing time in two screened cohorts."""
from pathlib import Path
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = 'Slot'
OTHERS = ('FullWidth','NoSweep','CEM384','FrenetOpt','MPPI')
METRICS = ('pass_time','goal','near','collided','jerk')
REPLICATES = 10000
SEED = 20270103


def load():
    with (HERE / 'screened.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 24 * 2 * 6
    assert {r['panel'] for r in rows} == {'reactive','passive'}
    assert {r['method'] for r in rows} == {BASE,*OTHERS}
    data = {}
    for r in rows:
        key = (r['panel'], r['method'], int(r['seed']), r['shift'])
        assert key not in data
        values = np.array([float(r[k]) for k in METRICS])
        assert np.isfinite(values).all()
        assert (0 < values[0] <= 16) and all(v in (0,1) for v in values[1:4])
        assert values[3] <= values[2] and (int(r['pass_ok']) or values[0]==16)
        data[key] = values
    return data


def compare():
    """Return marginal intervals. All conditions for a seed are drawn together."""
    data = load()
    draws = np.random.default_rng(SEED).integers(0, 24, (REPLICATES,24))
    for panel in ('reactive','passive'):
        def matrix(method):
            return np.array([[data[panel,method,s,z] for z in ('nominal','shift_sensor')]
                             for s in range(95000,95024)])
        slot = matrix(BASE)
        for method in OTHERS:
            ref = matrix(method)
            paired = (slot-ref).mean(axis=1)
            low,high = np.quantile(paired[draws].mean(axis=1),(.025,.975),axis=0)
            for j,k in enumerate(METRICS):
                yield [panel,method,k,slot[:,:,j].mean(),ref[:,:,j].mean(),
                       paired[:,j].mean(),low[j],high[j]]


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to enable validation.')
    print('panel,reference,metric,Slot_mean,reference_mean,Slot_minus_reference,low95,high95')
    for row in compare():
        print(','.join(row[:3]+[f'{x:.6f}' for x in row[3:]]))
