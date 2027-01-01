"""Prefix-constrained contingency planner with a speed-dependent road reserve."""
from __future__ import annotations
import ctypes as ct
import hashlib
import os
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from .governor import desired_speed
from .dynamics import VehicleGeometry
from .conformal import K

VARIANTS={'Branch':0, 'Nominal':1,'Shared':2,'NoTube':4,'NoRoad':8,'Short':16,
          'Unfiltered':0, 'Static':0,'NoGate':32}
VARIANTS.update({"Route":64,"RouteCommon":66,"RouteNoGate":96,"RouteNoTube":68,"RouteNoRoad":72,"RouteShort":80,"RouteNominal":65})
FIELDS=('a','yaw','worst','quality','viable','tube','full','split','prefix','index','n_eval','reserve')
ARR=np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')

@lru_cache(None)
def library():
    src=Path(__file__).with_name('branch_rollout.cpp')
    name=hashlib.sha256(src.read_bytes()).hexdigest()[:14]
    folder=src.parent/'__pycache__'
    folder.mkdir(exist_ok=True)
    shared=folder/('rollout-'+name+'.so')
    if not shared.exists():
        tmp=shared.with_suffix('.'+str(os.getpid())+'.so')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-Wall',str(src),'-o',str(tmp)],check=True)
        tmp.replace(shared)
    lib=ct.CDLL(str(shared))
    lib.branch_plan.argtypes=[ARR,ARR,ct.c_int,ARR,ARR,ct.c_int,ARR]+[ct.c_double]*5+[ct.c_int,ARR]
    lib.branch_plan.restype=None
    lib.single_hold.argtypes=[ARR,ARR,ct.c_double,ct.c_double,ARR]
    lib.single_hold.restype=None
    lib.support_check.argtypes=[ARR,ARR,ARR]
    lib.support_check.restype=ct.c_double
    return lib

def dimensions(geom,bottom,top):
    return np.array([geom.half_length,geom.half_width,geom.wheelbase,bottom,top],float)

def array(x):
    return np.ascontiguousarray(x,dtype=np.float64)

def robust_observations(history):
    """Transport each of the past five measurements to now using observed
    trapezoidal velocities. Median location, last-three median speed and
    circularly unwrapped heading, no access to simulated truth."""
    if not history:return {}
    ids=list(history)
    x=np.array([history[i][-5:] for i in ids],float)
    h=x[:,:,3]
    vel=x[:,:,2,None]*np.stack([np.cos(h),np.sin(h)],axis=-1)
    z=x[:,:,:2].copy()
    z[:,:-1]+=.05*np.cumsum((vel[:,1:]+vel[:,:-1])[:,::-1],axis=1)[:,::-1]
    heading=np.median(np.unwrap(h[:,-3:],axis=1),axis=1)
    values=np.column_stack((np.median(z,axis=1),np.maximum(0.,np.median(x[:,-3:,2],axis=1)),
                            (heading+np.pi)%(2*np.pi)-np.pi))
    return dict(zip(ids,values))

class BranchPlanner:
    def __init__(self,geom,method='Branch'):
        self.lib=library()
        self.geom=geom
        self.flags=VARIANTS[method]
        self.previous=(0.,0.)

    def plan(self,ego_state,obs,preds,issued,geometries,target_y,target_v,bottom,top):
        ids=list(preds)
        if set(ids)!=set(obs) or (issued and issued.ids!=tuple(ids)):
            raise ValueError('mismatched agent IDs')
        agents=np.zeros((len(ids),6))
        modes=np.zeros((len(ids),15,3))
        g=geometries or {}
        default=VehicleGeometry()
        for j,i in enumerate(ids):
            other=g.get(i,default)
            agents[j,:4]=obs[i]
            agents[j,4:]=other.half_length,other.half_width
            pred=preds[i]
            m=pred.probs.argmax()
            modes[j,:,:2]=pred.means[m,:15]
            modes[j,:,2]=pred.headings[m,:15]
        if issued is not None:
            k,i,m=np.nonzero(issued.active)
            ix=k,i,m
            theta=issued.angle[ix]
            shapes=array(np.column_stack([np.array(K)[k],issued.centers[ix],np.cos(theta),
                                          np.sin(theta),agents[i,4:],issued.axes[ix]]))
        else:
            shapes=np.empty((0,9))
        vf=desired_speed(ego_state,obs,geometries,self.geom,target_y,target_v)
        out=np.empty(len(FIELDS))
        self.lib.branch_plan(array(ego_state),dimensions(self.geom,bottom,top),len(ids),
                             agents,modes,len(shapes),shapes,target_y,target_v,vf,*self.previous,self.flags,out)
        self.previous=tuple(out[:2])
        return out[:2],dict(zip(FIELDS,out))
