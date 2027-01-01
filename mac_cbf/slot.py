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

FLAGS={'Slot':0,'NoRear':1,'NoSlot':2,'NoPass':4,'NoFilter':8,'NoSet':16}
OUT=('a','yaw','worst','viable','full','tube','split','reserve','index','quality','prefix','n_eval',
     'acc_ref','front','rear','window','goal_y','min_gap','base_gain','padded','changes','turns')

@lru_cache(None)
def slotlib():
    src=Path(__file__).with_name('slot.cpp')
    key=hashlib.sha256(src.read_bytes()+src.with_name('branch_rollout.cpp').read_bytes()).hexdigest()[:16]
    folder=src.parent/'__pycache__'
    folder.mkdir(exist_ok=True)
    so=folder/f'slot-{key}.so'
    if not so.exists():
        tmp=so.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-Wall','-Wextra',str(src),'-o',str(tmp)],check=True)
        tmp.replace(so)
    lib=ct.CDLL(str(so))
    lib.allocate.argtypes=[ARR,ARR,ct.c_int,ARR,ct.c_int,ARR]+[ct.c_double]*5+[ct.c_int,ARR]
    lib.allocate.restype=None
    return lib

def wrap(a):
    return math.remainder(a,2*math.pi)

class SlotPlanner:
    def __init__(self,geom,method='Slot'):
        self.lib=slotlib()
        self.flags=FLAGS[method]
        self.geom=geom
        self.previous=(0.,0.)
        self.goal=None
        self.memory={}

    def observe(self,obs,geos):
        tracks=np.empty((len(obs),9))
        recent={}
        default=VehicleGeometry()
        for j,(i,record) in enumerate(obs.items()):
            x,y,v,h=map(float,record)
            a=r=0.
            cross_age=100
            if i in self.memory and not (self.flags & 8):
                x0,y0,v0,h0,acc,rate,cross_age=self.memory[i]
                hp=h0+.1*rate
                vp=max(0.,v0+.1*acc)
                xp=x0+.05*(v0*math.cos(h0)+vp*math.cos(hp))
                yp=y0+.05*(v0*math.sin(h0)+vp*math.sin(hp))
                dx,dy,dv,dh=x-xp,y-yp,v-vp,wrap(h-hp)
                gain=.65 if math.hypot(dx,dy)<.42 else .21
                x=xp+gain*dx
                y=yp+gain*dy
                v=max(0.,vp+.5*min(1.3,max(-1.3,dv)))
                h=wrap(hp+.62*min(.25,max(-.25,dh)))
                a=min(3.,max(-6.,.73*acc+1.25*min(.9,max(-.9,dv))))
                r=min(.8,max(-.8,.71*rate+1.8*min(.14,max(-.14,dh))))
            cross_age=0 if abs(math.sin(h))>.60 else min(100,cross_age+1)
            recent[i]=(x,y,v,h,a,r,cross_age)
            g=(geos or {}).get(i,default)
            tracks[j]=x,y,v,h,a,r,g.half_length,g.half_width,cross_age
        self.memory=recent
        return tracks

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
        out=np.empty(len(OUT))
        self.lib.allocate(array(state),dimensions(self.geom,lo,hi),len(tracks),tracks,len(sets),sets,
                          y,v,*self.previous,y if self.goal is None else self.goal,self.flags,out)
        self.previous=tuple(out[:2])
        self.goal=float(out[16])
        return out[:2],dict(zip(OUT,out))
