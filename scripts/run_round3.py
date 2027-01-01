"""Paired driving experiments. All controller inputs are causal on published tracks."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
import sys,json,time,itertools,hashlib,argparse,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from mac_cbf.eval_round3 import FIELDS,simulate
from mac_cbf.predictor import TrajectoryPredictor
from mac_cbf.scenarios import InteractiveTrafficEnv
from mac_cbf.transfer import PerturbedTraffic
from mac_cbf.branch import library
OUT=ROOT/'results/round3'
MODEL=ROOT/'results/revised'
SC=('highway_cutin','onramp_merge','intersection_cross','braking_wave')
SH=('shift_behavioral','shift_multimodal','shift_sensor')

def references():
    with np.load(MODEL/'references.npz',allow_pickle=False) as data:
        return {k:data[k] for k in data.files}

def init():
    global net,refs
    net=TrajectoryPredictor(weights_path=MODEL/'predictor.pt')
    assert net.trained
    refs=references()
