"""Re-execute the 576 archived screened drives and compare six endpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_synthetic
from scripts import run_tits_revision_experiments as rev
from mac_cbf.urban import UrbanTraffic, PassiveUrbanTraffic
import torch
import numpy as np

KEYS = ["panel", "method", "seed", "shift"]
FIELDS = ["pass_ok", "pass_time", "near", "collided", "goal", "jerk"]
ENV = {"reactive": UrbanTraffic, "passive": PassiveUrbanTraffic}
PLANNERS = ["Slot", "FullWidth", "NoSweep", "FrenetOpt", "MPPI", "CEM384"]


def execute(row):
    drive = rev.run_episode(rev._G_NET, rev._G_REFS, row["method"], "intersection_cross",
                            row["shift"], int(row["seed"]), None, None,
                            ENV[row["panel"]], rev._G_SO)
    ref = np.array([float(row[k]) for k in FIELDS])
    obs = np.array([drive[k] for k in FIELDS])
    return {**{k:row[k] for k in KEYS}, **{k:drive[k] for k in FIELDS},
            "max_abs_err":float(np.abs(ref-obs).max()),
            "matched":int(np.allclose(ref,obs,atol=1e-6,rtol=1e-6))}


def schedule():
    with (ROOT/"comparison/screened.csv").open() as f:
        tasks = list(csv.DictReader(f))
    wanted = set(product(ENV,PLANNERS,map(str,range(95000,95024)),("nominal","shift_sensor")))
    assert len(tasks)==576 and {tuple(r[k] for k in KEYS) for r in tasks}==wanted
    return tasks


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=1)
    args = parser.parse_args()
    run_synthetic.verify()
    tasks = schedule()
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = ROOT/"results/synthetic/screened_verification.csv"
    out.parent.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(args.workers,mp_context=get_context("fork"),
            initializer=rev._init_worker,initargs=(str(rev.build_static_env_lib()),)) as pool:
        with out.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=KEYS+FIELDS+["max_abs_err","matched"])
            writer.writeheader()
            mismatches = 0
            for i,result in enumerate(pool.map(execute,tasks,chunksize=2),1):
                writer.writerow(result)
                mismatches += 1-result["matched"]
                if i%48==0:
                    stream.flush()
                    print(i,"of 576",mismatches,"mismatched",round(time.monotonic()-start,1),"s",flush=True)
        if mismatches:
            raise SystemExit(f"Check the mismatches in {out.name}")
        print("Matched all 576 runs, six checked fields per run.")
