"""Independent verification of the archived convex exclusion inequalities, standard library only."""
from fractions import Fraction
from pathlib import Path
import argparse
import json
import csv
import math

HERE=Path(__file__).resolve().parent

def vector(row):
    assert len(row)==36 and all(map(math.isfinite,row)) and max(row[1:])<=3
    return list(map(Fraction,row))

def H(row,t):
    return sum((1750-31*k)*max(0,t-g) for k,g in enumerate(row[1:],start=1))

def check(p):
    with (p/'inverse.csv').open() as f:
        expected={(r['episode']+'_'+r['tick']+'_'+r['method']):int(r['support'])
                  for r in csv.DictReader(f) if int(r['excluded'])}
    assert len(expected)==39
    proofs=targets=knots=0
    gaps=[]
    for line in (p/'witnesses.jsonl').read_text().splitlines():
        key,rows=json.loads(line)
        assert max(len(w) for _,_,w in rows)==expected.pop(key)
        proofs+=1
        assert len(rows)==len(set(tuple(r[0]) for r in rows))
        for target,rivals,w in rows:
            assert len(rivals)==len(w)>0 and all(type(q) is int and q>0 for q in w)
            targets+=1
            z=vector(target)
            y=list(map(vector,rivals))
            gap=z[0]-sum(q*r[0] for r,q in zip(y,w))/sum(w)
            assert gap>Fraction(1,10**6)
            gaps.append(gap)
            for t in set(z[1:]+[Fraction(3)]):
                assert sum(w)*H(z,t)>=sum(q*H(r,t) for r,q in zip(y,w))
                knots+=1
    assert not expected
    print(proofs,'witnesses,',targets,'target records,',knots,
          'knot inequalities, minimum base gap',float(min(gaps)))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rerun',action='store_true')
    check(HERE.parent/'results/common_time' if ap.parse_args().rerun else HERE)
