"""Run the static penalty calibration and an independent non-crossing test."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import argparse
import os
import subprocess
import sys
import time
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from design import ROOT, OUT, SCENES, SHIFTS, GRID, FIELDS, KEY, select, check
from scripts import run_tits_revision_experiments as rev
import run_synthetic
import pandas as pd
import torch


def compile_static(name):
    onset, weight = GRID[name]
    source = (ROOT/"mac_cbf/slot4.cpp").read_text()
    for old,new in [
        ("const double rx=.05*(vx-o.vx),ry=.05*(p.v*s-o.vy);", "const double rx=0.,ry=0.;"),
        ("weight*125.*sq(max(0.,.90-margin))", f"weight*{weight}.*sq(max(0.,{onset}-margin))"),
    ]:
        assert source.count(old)==1
        source = source.replace(old,new)
    lib = OUT/(name+".so")
    subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared","-I",str(ROOT/"mac_cbf"),
                    "-x","c++","-","-o",str(lib)],input=source.encode(),check=True)
    return lib


def drive(job):
    seed,scene,shift,arm = job
    method = "Envelope" if arm=="Envelope" else "EnvelopeStatic"
    out = rev.run_episode(rev._G_NET,rev._G_REFS,method,scene,shift,seed,
                          None,None,rev.InteractiveTrafficEnv,libs[arm])
    return dict(method=arm, **{k:out[k] for k in KEY+FIELDS})


def panel(pool,seeds,methods,name):
    jobs = list(product(seeds,SCENES,SHIFTS,methods))
    rows = []
    for i,row in enumerate(pool.map(drive,jobs,chunksize=2),1):
        rows.append(row)
        if i%54==0:
            print(name,i,"of",len(jobs),"elapsed",round(time.monotonic()-start,1),flush=True)
    df = pd.DataFrame(rows)
    check(df,seeds,methods)
    path = OUT/(name+".csv")
    df.to_csv(path,index=False)
    return pd.read_csv(path)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    start = time.monotonic()
    run_synthetic.verify()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    libs = dict.fromkeys(("Envelope","EnvelopeStatic"),rev.build_static_env_lib())
    libs.update({name:compile_static(name) for name in GRID})
    with ProcessPoolExecutor(args.workers,mp_context=get_context("fork"),
                             initializer=rev._init_worker,initargs=(str(libs["Envelope"]),)) as pool:
        fit = panel(pool,range(93000,93012),list(GRID),"calibration")
        pick = select(fit)
        panel(pool,range(395800,395824),["Envelope","EnvelopeStatic",pick],"evaluation")
