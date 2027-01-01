"""Check exact repetition of the ordered synthetic candidate arrays at disagreement ticks."""
from pathlib import Path
import argparse
import csv
import hashlib
from collections import defaultdict
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'results/common_time'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    root=OUT if args.rerun else HERE
    keys=defaultdict(set)
    with (root/'inverse.csv').open() as f:
        for r in csv.DictReader(f):
            k=(int(r['episode']),int(r['tick']))
            keys[k].add('any')
            if int(r['excluded']):keys[k].add(r['method'])
    if args.rerun:
        import numpy as np
        with (OUT/'tables.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(('episode','tick','rows','digest'))
            for i in sorted(set(k[0] for k in keys)):
                with np.load(OUT/'alternatives'/f'episode_{i:03d}.npz',allow_pickle=False) as data:
                    for t in sorted(map(int,data.files)):
                        a=data[str(t)]
                        assert a.ndim==2 and a.shape[1]==75 and (i,t) in keys
                        w.writerow((i,t,len(a),hashlib.sha256(a.astype('<f8').tobytes()).hexdigest()))
    with (root/'tables.csv').open() as f:
        rows=list(csv.DictReader(f))
    mapping={(int(r['episode']),int(r['tick'])):(int(r['rows']),r['digest']) for r in rows}
    assert len(rows)==len(mapping) and set(mapping)==set(keys)
    with (HERE/'commands.csv').open() as f:cmd=list(csv.DictReader(f))
    for field in ['any','Static','Dynamic']:
        subset=[k for k in keys if field in keys[k]]
        print(field,len(subset),'logged decisions',len(set(mapping[k] for k in subset)),
              'distinct tables',len(set(cmd[i]['seed'] for i,t in subset)),'seed identifiers')
    assert all('Static' in flags for flags in keys.values() if 'Dynamic' in flags)

if __name__=='__main__':main()
