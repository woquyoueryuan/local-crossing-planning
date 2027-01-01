"""A common, site-blind policy. No scene classification, future poses or ids as features."""
from __future__ import annotations
import ctypes as ct
import math,os,hashlib,subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from .branch import array,ARR,dimensions
from .dynamics import VehicleGeometry
from .conformal import K

from .slot import SlotPlanner, OUT, wrap

FLAGS={'Slot':0,'GuideOnly':2,'CostOnly':1,'Neither':3,'NoSweep':4,'FullWidth':32,
       'Envelope':64,'NoFloor':64|128,'FixedCap':64|256}
EXTRA=('back_gap','closing','guide_upper','guide_lower','guide_binds','cap',
       'anchor_index','anchor_dx','anchor_urgent','anchor_gap','risk_cost','motion_gap','eligible','replaced')
TRACE=('x','y','v','psi','a','yaw','G','W','motion_gap','pressure','threat','goal_y')
OUT4=OUT+EXTRA

@lru_cache(None)
def slotlib4():
    src=Path(__file__).with_name('slot4.cpp')
    key=hashlib.sha256(src.read_bytes()+src.with_name('branch_rollout.cpp').read_bytes()).hexdigest()[:16]
    folder=src.parent/'__pycache__'
    folder.mkdir(exist_ok=True)
    so=folder/f'slot4-{key}.so'
    if not so.exists():
        tmp=so.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra',str(src),'-o',str(tmp)],check=True)
        tmp.replace(so)
    lib=ct.CDLL(str(so))
    lib.allocate4.argtypes=[ARR,ARR,ct.c_int,ARR,ct.c_int,ARR]+[ct.c_double]*5+[ct.c_int,ARR,ARR]
    lib.allocate4.restype=None
    return lib


class Planner4(SlotPlanner):
    def __init__(self,geom,method='Slot',trace=False):
        super().__init__(geom,'Slot')
        self.lib=slotlib4()
        self.flags=FLAGS[method] | (512 if trace else 0)
        self.trace=np.empty((768,35,len(TRACE))) if trace else np.empty(0)

    def plan(self,state,obs,preds,issued,geos,y,v,lo,hi,history):
        if len(state)!=4 or not lo<hi or tuple(obs)!=tuple(preds) or (issued and issued.ids!=tuple(preds)):
            raise ValueError('id alignment')
        tracks=self.observe(obs,geos)
        if issued is None or self.flags&16:
            sets=np.empty((0,10))
        else:
            k,i,m=np.nonzero(issued.active)
            z=k,i,m
            h=issued.angle[z]
            sets=array(np.column_stack((np.array(K)[k],issued.centers[z],
                              np.cos(h),np.sin(h),tracks[i,6:8],issued.axes[z],np.exp(-4*issued.cost[i,m]))))
        out=np.empty(len(OUT4))
        self.lib.allocate4(array(state),dimensions(self.geom,lo,hi),len(tracks),tracks,len(sets),sets,
                          y,v,*self.previous,y if self.goal is None else self.goal,self.flags,out,self.trace)
        self.previous=tuple(out[:2])
        self.goal=float(out[16])
        return out[:2],dict(zip(OUT4,out))
