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

from .slot4 import OUT4,TRACE
# Controlled variants. The inactive implementation retains all R4 scores.
FLAGS={'Mirror':64|1024|2048, 'Order':64,'NoEscape':64|1024,'NoHold':64|8192,
       'NoOrder':64|2048,'Reserve':64|4096,'Early':64|4096|2048,'Routed':64,'Eager':64|16384}
NEW=('catch_s','exit_offer','divert','cross_gate','plane_dx','env_index','env_gain',
     'env_urgent','env_g','env_reserve','env_window','env_pass','chosen_pass','through_g',
     'saturation','exit_target','retimed','rear_cap','road_reserve_min')
OUT5=OUT4+NEW

@lru_cache(None)
def slotlib5():
    src=Path(__file__).with_name('slot5.cpp')
    key=hashlib.sha256(src.read_bytes()+src.with_name('conflict5.h').read_bytes()+src.with_name('branch_rollout.cpp').read_bytes()).hexdigest()[:16]
    folder=src.parent/'__pycache__'
    folder.mkdir(exist_ok=True)
    so=folder/f'slot5-{key}.so'
    if not so.exists():
        tmp=so.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra',str(src),'-o',str(tmp)],check=True)
        tmp.replace(so)
    lib=ct.CDLL(str(so))
    lib.allocate5.argtypes=[ARR,ARR,ct.c_int,ARR,ct.c_int,ARR]+[ct.c_double]*5+[ct.c_int,ARR,ARR,ct.c_double,ct.c_double,ARR]
    lib.allocate5.restype=None
    return lib


class Planner5(SlotPlanner):
    def __init__(self,geom,method='Order',trace=False):
        super().__init__(geom,'Slot')
        self.lib=slotlib5()
        self.flags=FLAGS[method] | (512 if trace else 0)
        self.hold=0
        self.exit_y=0.
        self.trace=np.empty((816,35,len(TRACE))) if trace else np.empty(0)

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
        # Six measured centres, including the current one. No future derivative.
        approach=array([(h[-1][1]-h[-6][1])/.5 if len(h)>=6 else 0.
                        for h in (history.get(i,[]) for i in obs)])
        out=np.empty(len(OUT5))
        self.lib.allocate5(array(state),dimensions(self.geom,lo,hi),len(tracks),tracks,len(sets),sets,
                          y,v,*self.previous,y if self.goal is None else self.goal,self.flags,out,self.trace,self.exit_y,float(self.hold),approach)
        if self.hold>0:
            self.hold-=1
            if self.hold==0:self.hold=-1
        elif out[38] and not self.flags&8192:
            self.exit_y=float(out[51])
            self.hold=30
        self.previous=tuple(out[:2])
        self.goal=float(out[16])
        return out[:2],dict(zip(OUT5,out))
