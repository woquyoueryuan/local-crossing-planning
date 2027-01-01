"""Synthetic-only learning for the 1.5 s rear migration and occupancy heads."""
from __future__ import annotations
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from pathlib import Path
import hashlib
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize

from mac_cbf.risk6 import (MODEL_DIR, features, RiskModel, DT, HISTORY, HORIZON, STRIP_M,
                           CLOSER_M, DISPLACEMENT_M, OPERATING_POINT)

MODEL_DIR = ROOT/"results"/"refit"/"migration"
# Independent generator streams, unrelated to simulator seeds or recordings.
SPLITS = {"train":(681001,16000), "validation":(681002,3000),
          "calibration":(681003,4000),"threshold":(681004,3000),"test":(681005,1200)}
METHODS = (42,43,44)
KINDS = ("cross","through","cancel","away","wander")
REGIMES = ("precise","nominal","rough","spike","heavy")
STEPS = np.arange(5,56,5)
EPOCHS = 18


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def targets(y,future,target):
    inward = np.where(target>=y,1.,-1.)*(future-y)
    closer = np.abs(target-y) - np.abs(target-future)
    migration = (inward>=DISPLACEMENT_M)&(closer>=CLOSER_M)
    return np.stack([migration,np.maximum(inward,0.),np.abs(target-future)<=STRIP_M],axis=-1)


def trajectories(split):
    stream,n = SPLITS[split]
    rng = np.random.default_rng([stream, 211])
    def uniform(a,b):
        return rng.uniform(a,b,(n,1))
    t = np.arange(86)[None,:]*DT
    kind = rng.choice(len(KINDS),(n,1),p=[.40,.30,.12,.08,.10])
    side = rng.choice([-1.,1.],(n,1))
    target = uniform(-5.,5.)
    width = uniform(3.05,4.30)
    y0 = target - side*width
    onset = uniform(.55,2.95)
    duration = uniform(2.7,5.8)
    q = np.clip((t-onset)/duration,0.,1.)
    # Test motions have asymmetric time warps and a raised-cosine velocity
    # profile. None of the synthetic controllers is imported here.
    if split == "test":
        skew = rng.choice([-1.,1.],(n,1))*uniform(.18,.50)
        z = q+skew*q*(1.-q)
        progress = z - np.sin(2.*np.pi*z)/(2.*np.pi)
        rate = (1.-np.cos(2.*np.pi*z))*(1.+skew*(1.-2.*q))/duration
    else:
        blend = uniform(0.,1.)
        progress = blend*q**3*(10.-15.*q+6.*q*q)+(1.-blend)*q*q*(3.-2.*q)
        rate = (blend*30.*q*q*(1.-q)**2 + (1.-blend)*6.*q*(1.-q))/duration
    motion = width*progress
    velocity = width*rate
    amplitude = uniform(.28,1.45)
    motion = np.where(kind==2,amplitude*np.sin(np.pi*q)**2,motion)
    velocity = np.where(kind==2,amplitude*np.pi*np.sin(2.*np.pi*q)/duration,velocity)
    factor = np.choose(kind,[1.,0.,1.,-.85,0.])
    wave = np.where(kind==4,uniform(.18,.50),uniform(0.,.11))
    freq = uniform(.40,1.35)
    angle = freq*t+uniform(-np.pi,np.pi)
    y = y0 + side*motion*factor + wave*np.sin(angle)
    vy = side*velocity*factor + wave*freq*np.cos(angle)
    speed = uniform(14.,39.)
    acceleration = uniform(-1.0,1.)
    vx = speed + acceleration*t
    x = uniform(-80.,25.) + speed*t + .5*acceleration*t*t
    truth = np.stack((x,y,np.hypot(vx,vy),np.arctan2(vy,vx)),axis=-1)
    return dict(states=truth, target=target[:,0],kind=kind[:,0],onset=onset[:,0],
                duration=duration[:,0],speed=speed[:,0])


def observe(scene, split, regime=None):
    states = scene["states"]
    n,L,_ = states.shape
    stream,_ = SPLITS[split]
    rng = np.random.default_rng([stream,3991])
    chosen = rng.choice(len(REGIMES),n,p=[.18,.44,.16,.12,.10])
    if regime is not None:
        chosen[:] = REGIMES.index(regime)
    scales = np.array([[.008,.007,.025,.0018],[.06,.04,.1,.01],[.18,.12,.35,.025],
                       [.06,.04,.1,.01],[.75,.45,.95,.08]])
    err = rng.normal(size=states.shape)*scales[chosen,None,:]
    mask = (chosen==3)[:,None] & (rng.random((n,L)) < .08)
    err[mask] += rng.standard_t(3.,(int(mask.sum()),4))*[.85,.55,.75,.055]
    severe = chosen==4
    err[severe,:,:3] = rng.standard_t(2.4,(int(severe.sum()),L,3))*[.75,.45,.95]
    if split=="test" and regime=="heavy":
        # OOD combination of heavy tails, occasional horizontal jumps and yaw jitter.
        m = rng.random((n,L))<.12
        err[m,:2] += rng.choice([-1.,1.],size=(int(m.sum()),2))*[1.6,.9]
    clip = np.array([3.5,3.5,4.5,.30])
    return states+np.clip(err,-clip,clip),chosen


def samples(split, regime=None, position_only=False):
    scene = trajectories(split)
    obs,reg = observe(scene,split,regime)
    if position_only:
        obs[...,3] = 0.
    n = len(obs)
    history = obs[:,STEPS[:,None]+np.arange(-5,1)].reshape(-1,6,4)
    rng = np.random.default_rng([SPLITS[split][0],1229])
    short = rng.choice([0,1,2],len(history),p=[.88,.06,.06])
    for k in (1,2):
        ix = short==k
        history[ix,:k] = history[ix,k:k+1]
    target = scene["target"][:,None]
    x,valid = features(history,np.repeat(scene["target"],len(STEPS)))
    if not valid.all():
        raise ValueError("Insufficient training observations")
    y = scene["states"][...,1]
    labels = targets(y[:,STEPS], y[:,STEPS+HORIZON], target)
    return torch.from_numpy(x),torch.tensor(labels.reshape(-1,3),dtype=torch.float32),scene["kind"],reg


def loss(z,y):
    prob = F.binary_cross_entropy_with_logits(z[:,0],y[:,0])
    distance = F.mse_loss(F.softplus(z[:,1]),y[:,1])
    occupancy = F.binary_cross_entropy_with_logits(z[:,2],y[:,2])
    return prob + .30*distance + .35*occupancy


def affine(z,y):
    # Positive slopes retain ranking. Fit only on the dedicated calibration set.
    def objective(v):
        a = v[0]*z+v[1]
        prob = 1./(1.+np.exp(-np.clip(a,-60,60)))
        resid = prob-y
        return (np.logaddexp(0.,a)-y*a).mean(),np.array([(resid*z).mean(),resid.mean()])
    result = minimize(objective,[1.,0.],method="L-BFGS-B",jac=True,bounds=[(.1,5.),(-5.,5.)])
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x


def fit(seed, datasets, name):
    root = MODEL_DIR/name
    root.mkdir(parents=True,exist_ok=True)
    x,y,_,_ = datasets["train"]
    vx,vy,_,_ = datasets["validation"]
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1],48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,3))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS)
    best,log = np.inf,[]
    for epoch in range(1,EPOCHS+1):
        net.train()
        total = 0.
        for batch in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad()
            objective = loss(net(x[batch]),y[batch])
            objective.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            total += float(objective.detach())*len(batch)
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            value = float(loss(net(vx),vy))
        log.append(dict(epoch=epoch,train=total/len(x),validation=value))
        if value < best:
            best = value
            weights = {key:p.detach().clone() for key,p in net.state_dict().items()}
        if epoch%6==0:
            print(name,log[-1],flush=True)
    net.load_state_dict(weights)
    torch.save(weights,root/"weights.pt")
    cx,cy,_,_ = datasets["calibration"]
    tx,ty,kinds,_ = datasets["threshold"]
    with torch.inference_mode():
        if float(loss(net(vx),vy))!=best:
            raise ValueError("Checkpoint mismatch")
        raw = net(cx).double().numpy()
        threshold_logits = net(tx)[:,0].double().numpy()
    scale,bias = np.array([affine(raw[:,i],cy[:,i].double().numpy()) for i in (0,2)]).T
    curve = 1./(1.+np.exp(-np.clip(threshold_logits*scale[0]+bias[0],-60,60)))
    peaks = curve.reshape(len(kinds),-1)[kinds==1].max(1)
    rank = min(len(peaks),int(np.ceil(.99*(len(peaks)+1))))
    quantile = np.partition(peaks,rank-1)[rank-1]
    threshold = max(OPERATING_POINT,float(quantile))
    export = dict(scale=scale,bias=bias,threshold=threshold)
    for j,i in enumerate((0,2,4)):
        export[f"w{j}"] = weights[f"{i}.weight"].numpy()
        export[f"b{j}"] = weights[f"{i}.bias"].numpy()
    path = root/"model.npz"
    np.savez_compressed(path,**export)
    meta = dict(seed=seed,best=min(log,key=lambda item:item["validation"]),history=log,
                scale=scale.tolist(),bias=bias.tolist(),straight_tracks=len(peaks),rank=rank,
                straight_peak_quantile=float(quantile),threshold=threshold,training_windows=len(x),
                calibration_windows=len(cx),parameters=sum(p.numel() for p in net.parameters()),
                sha256={p.name:digest(p) for p in (path,root/"weights.pt")})
    write(root/"train.json",meta)
    print("READY",name,threshold,digest(path),flush=True)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    write(MODEL_DIR/"protocol.json",dict(
        generator_streams=SPLITS, steps=STEPS.tolist(), modes=KINDS, regimes=REGIMES,
        horizon_steps=HORIZON,history_steps=HISTORY,dt=DT,optimization_seeds=METHODS,epochs=EPOCHS,
        objective="migration BCE + .30 projected positive displacement MSE + .35 occupancy BCE",
        optimizer="AdamW .003 cosine, weight decay .0001, batch 1024, gradient clip 2",
        selection="minimum validation objective, then affine logistic calibration on disjoint trajectories",
        fixed_threshold=OPERATING_POINT,alternative="max(.65, 99th percentile through-track peak on threshold split)",
        event="1.5 s net displacement toward target >= .8 m and target distance shrinks >= .5 m",
        occupancy="centre inside target +/- 1.85 m at 1.5 s",
        threads=1,numpy=np.__version__,torch=torch.__version__,
        sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/"mac_cbf/risk6.py"]}))
    data = {s:samples(s) for s in SPLITS if s!="test"}
    for seed in METHODS:
        fit(seed,data,f"seed{seed}")
    # One-seed ablations keep the same split, optimization budget and selection.
    reduced = {**data,"train":samples("train","nominal")}
    fit(42,reduced,"nominal_only")
    positions = {s:samples(s,position_only=True) for s in data}
    fit(42,positions,"no_yaw")


if __name__=="__main__":
    main()
