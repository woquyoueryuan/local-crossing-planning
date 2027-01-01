"""Small CPU model for an adjacent vehicle's 1.5 s target-directed motion.

Inputs are the most recent sampled states and a lateral lane centre, in metres.
No vehicle identity, road, ego intent, simulation state or future labels enter.
"""
from __future__ import annotations
from pathlib import Path
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "results/round6/training"
HISTORY, HORIZON, DT = 6, 15, .1
DISPLACEMENT_M, CLOSER_M, STRIP_M = .8, .5, 1.85
OPERATING_POINT = .65


def features(z, target):
    """Extract causal, translation- and mirror-invariant features.

    The velocity channel is an independent consistency check for apparent
    movement in measured position. The longitudinal coordinate never enters
    except for distinguishing duplicate padding from a repeated lateral pose.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 3 or z.shape[1:] != (HISTORY,4) or not np.isfinite(z).all():
        raise ValueError("Expected finite [batch,6,4] histories")
    target = np.broadcast_to(np.asarray(target,dtype=float), (len(z),))
    if not np.isfinite(target).all():
        raise ValueError("Invalid lane centre")
    valid = (z[:,1:] != z[:,:-1]).any(-1)
    pairs = valid.sum(1)
    y = z[:,:,1]
    v = z[:,:,2]
    centre = np.median(y[:, -3:],axis=1)
    side = np.where(target >= centre, 1., -1.)
    dy = (y-centre[:,None])*side[:,None]
    vy = v*np.sin(z[:,:,3])*side[:,None]
    diff = np.diff(dy,axis=1)
    innovation = np.abs(diff-.05*(vy[:,1:]+vy[:,:-1]))
    slope = (dy*np.arange(-2.5,3.)).sum(1)/1.75
    robust = -np.median(dy[:,:3],axis=1)/.3
    start = np.median(vy[:,:3],axis=1)
    end = np.median(vy[:,3:],axis=1)
    med = np.median(vy,axis=1)
    distance = np.abs(target-centre)
    # Explicit measurement quality and consistency statistics accompany
    # ordered residuals, so an isolated jump is distinguishable from a turn.
    aux = np.stack([
        slope,robust,med,start,end,end-start,end-robust,
        np.median(np.abs(vy-med[:,None]),axis=1)*2.,
        np.median(innovation,axis=1)*6.,innovation.max(1)*3.,
        (distance-3.)*.7,np.median(np.abs(v),axis=1)/20.-1.,
        (pairs-5.)/2.],axis=1)
    x = np.column_stack((dy*3.,vy,diff*6.,aux))
    return np.clip(x,-5.,5.).astype(np.float32),pairs>=3


def prepared(history):
    if len(history) == 0:
        return np.zeros((HISTORY,4))
    h = np.asarray(history[-HISTORY:],dtype=float)
    if h.ndim != 2 or h.shape[1] != 4:
        raise ValueError("Each vehicle state must have [x,y,speed,yaw]")
    return np.pad(h,((HISTORY-len(h),0),(0,0)),mode="edge") if len(h)<HISTORY else h


class RiskModel:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as archive:
            for key in ("w0","b0","w1","b1","w2","b2","scale","bias","threshold"):
                setattr(self,key,archive[key])
        self.threshold = float(self.threshold)

    def predict(self, histories, target_y, calibrated=True):
        """[migration probability, expected positive displacement, occupancy]."""
        x, active = features(histories,target_y)
        h = np.tanh(x@self.w0.T + self.b0)
        h = np.tanh(h@self.w1.T + self.b1)
        raw = (h@self.w2.T + self.b2).astype(float)
        logits = raw[:,[0,2]]
        if calibrated:
            logits = logits*self.scale + self.bias
        raw[:,[0,2]] = 1./(1.+np.exp(-np.clip(logits,-60.,60.)))
        raw[:,1] = np.logaddexp(0.,raw[:,1])
        raw[~active] = 0.
        return raw

    def __call__(self, history, target_y):
        if len(history) < 4:
            return 0.,0.
        y = self.predict(prepared(history)[None],target_y)[0]
        return float(y[0]),float(y[1])


def load_model(seed=42):
    """Load the deterministic, CPU-only deployment archive."""
    return RiskModel(MODEL_DIR/f"seed{int(seed)}"/"model.npz")
