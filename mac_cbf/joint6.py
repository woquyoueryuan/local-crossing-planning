"""Joint clearance and follower response planner, with causal migration forecasts."""
import math,os,ctypes as ct,hashlib,subprocess
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import eval5
from .branch import array,ARR,dimensions
from .slot5 import Planner5,FLAGS
from .risk6 import load_model
from .scenarios import InteractiveTrafficEnv
METHODS=('Joint','Kinematic','NoBurden','NoExchange','NoSmooth')
EXTRA='policy6 accepted6 turn_prob migration6 catch6 side6 ref_a6 ref_z6 ref_gain6 ref_gap6 ref_dv6 ref_peak6 ref_sep6 extra6 added_index6 brake_dv6 brake_peak6 g6 urgent6 first6 dx6 aim6 road6 other6 focus6'.split()
FIELDS=eval5.FIELDS+EXTRA
def sources():
    return ['mac_cbf/'+x for x in ('joint6.cpp','joint6.py','risk6.py','slot5.cpp','conflict5.h',
           'slot5.py','slot4.py','slot.py','eval5.py','branch_rollout.cpp')]+['results/round6/training/seed42/model.npz']
@lru_cache(None)
def library6():
    src=Path(__file__).with_name('joint6.cpp')
    k=hashlib.sha256(b''.join(src.with_name(f).read_bytes() for f in ('joint6.cpp','conflict5.h','branch_rollout.cpp'))).hexdigest()[:16]
    dest=src.parent/'__pycache__'/('joint6-'+k+'.so')
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix(f'.{os.getpid()}.so')
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-Wall','-Wextra',str(src),'-o',str(tmp)],check=True)
        tmp.replace(dest)
    lib=ct.CDLL(str(dest))
    lib.refine6.argtypes=[ARR,ARR,ct.c_int,ARR,ARR,ARR,ARR]
    lib.refine6.restype=None
    return lib
@lru_cache(None)
def predictor():return load_model(42)
def bound(distance,v,vx):
    if vx<=30. or distance<=0.:return 100.
    r=max(0.,30.-v)/3.5
    t=(distance-1.75*r*r)/(vx-30.)
    if t<r:
        d=vx-v
        t=2*distance/(d+math.sqrt(max(0.,d*d-7*distance)))
    return t
class Planner6(Planner5):
    def __init__(self,geom,method='Joint',trace=False):
        if method not in METHODS:raise ValueError(method)
        super().__init__(geom,'NoEscape',trace=trace)
        self.method=method
        self.kernel=library6()
        self.learned=predictor() if method!='Kinematic' else None
        self.locked=None
        self.wide=False
        self.keep=0
        self.start=True
        self.trace6=np.zeros((136,35,8)) if trace else np.empty(0)
    def observe(self,obs,geos):
        self.tracks=super().observe(obs,geos)
        # Preserve the far component of the free strip when two fast
        # followers occupy both the destination and the adjacent channel.
        x,y=self.route
        closing=[(abs(b-y),w) for a,b,u,q,_,_,_,w,_ in self.tracks
                 if x-42.<a<x and u*math.cos(q)>30.35 and abs(b-y)<5.]
        if len(closing)>1 and any(d<self.geom.half_width+w for d,w in closing):
            self.wide=True
        self.flags=FLAGS['Order' if self.wide else 'NoEscape'] | (self.flags & 512)
        return self.tracks
    def detect(self,state,hist,y,v,lo,hi,rec):
        x,py,speed,h=state
        mode=0;idx=-1;p=advance=side=0.;deadline=100.;aim=y
        cross=False;fine=False
        records=list(self.memory)
        if self.wide:return 0,idx,side,aim,p,advance,deadline
        if self.locked is not None:
            key,side,aim,age=self.locked
            if key not in self.memory or age>=62:
                self.locked=None;self.keep=35
            else:
                idx=records.index(key)
                ox,oy,u,q,_,_,a,b,_=self.tracks[idx]
                sep=ox-x-self.geom.half_length-a
                if sep>1.35 or (age>17 and ox<x-10 and u*math.cos(q)<speed-1.):
                    self.locked=None;self.keep=35
                else:
                    self.locked=key,side,aim,age+1
                    if self.learned is not None:p,advance=self.learned(hist[key],y)
                    else:p,advance=1.,max(0.,1.5*side*u*math.sin(q))
                    if age<22 and side*(y-oy)>2.32 and side*u*math.sin(q)<.30 and advance<.55 and abs(py-y)<2.8:
                        self.locked=None;self.keep=14
                        return 3,idx,side,y,p,advance,0.
                    return 2,idx,side,aim,p,advance,0.
        for i,(a,b,u,q,acc,r,l,w,age) in enumerate(self.tracks):
            vx=u*math.cos(q);vy=u*math.sin(q)
            dx=x-a;dist=abs(y-b)
            if abs(math.sin(q))>.5 and u>3. and abs(dx)<85:cross=True
            if abs(dx)<15.+speed and abs(b-py)<6. and abs(b-py)>self.geom.half_width+w-.2:fine=True
            if vx<30.35 or math.cos(q)<.94 or dist>4.7 or v<26.:continue
            tc=bound(dx-l-self.geom.half_length,speed,vx)
            if tc>5.2:continue
            key=records[i];sign=1. if y>b else -1.
            if dist<.7:sign=1. if y>(hi+lo)*.5 else -1.
            inward=sign*vy
            history=hist[key]
            if self.learned is not None:prob,mig=self.learned(history,y)
            else:
                trend=sign*(history[-1][1]-history[-6][1])/.5 if len(history)>=6 else 0.
                prob=float(trend>.23 and inward>.12)
                mig=max(0.,1.5*inward)
            if tc>deadline:continue
            idx=i;side=sign;deadline=tc;p=prob;advance=mig
            mode=1;aim=y
            narrow=dist<self.geom.half_width+w-.12
            trend=sign*(history[-1][1]-history[-6][1])/.5 if len(history)>=6 else 0.
            # If the far channel is occupied, an ambiguous migration
            # may still reverse. Retain a straight-through escape until
            # there is coherent movement and enough time to exchange.
            contested=any(j!=i and 4.9<sign*(y-c)<9.2 and
                          abs(a0-x+(v0*math.cos(h0)-30.)*min(3.,tc))<l0+self.geom.half_length+4.
                          for j,(a0,c,v0,h0,_,_,l0,_,_) in enumerate(self.tracks))
            # Slow closing and free far-side space favour an earlier exchange.
            # Discount cancellation only after coherent measured migration.
            cue=prob>.65 and inward>.35 and trend>.18 and tc>1.30 and acc>-.95
            if contested and vx>32.:
                cue=cue and inward>.65 and trend>.37 and tc>1.48
                narrow=narrow and tc>1.3
            elif tc<2.70 and dist>2.85:aim=y-sign*.54
            if vx>32. and tc<1.55 and dist>2.5:cue=False
            if vx<=32. and tc<2. and inward>.28 and trend>.14 and prob>.52 and tc>1.30 and acc>-.95:
                cue=True
            if (cue or narrow) and tc<3.65 and self.method!='NoExchange':
                aim=y-sign*3.48
                if lo+self.geom.half_width+.09<aim<hi-self.geom.half_width-.09:mode=2
                else:aim=y
        if mode==0 and self.keep:
            self.keep-=1;mode=3
            if abs(py-y)<.15:self.keep=0
        if mode==0 and cross and self.method!='NoSmooth' and rec['min_gap']>.45:mode=5
        if mode==0 and fine and rec['min_gap']<.70 and not cross and hi-lo>2*self.geom.half_width+.05:mode=4
        return mode,idx,side,aim,p,advance,deadline
    def plan(self,state,obs,preds,issued,geos,y,v,lo,hi,history):
        self.route=state[0],y
        prev=self.previous
        action,r=super().plan(state,obs,preds,issued,geos,y,v,lo,hi,history)
        mode,i,side,aim,p,d,tc=self.detect(state,history,y,v,lo,hi,r)
        report=dict.fromkeys(EXTRA,0.)
        report.update(policy6=mode,side6=side,turn_prob=p,migration6=d,catch6=tc,ref_a6=action[0],
            ref_z6=action[1],ref_gain6=r['base_gain'],ref_gap6=r['min_gap'])
        if mode:
            args=array([y,v,r['cap'],*prev,*action,r['base_gain'],r['min_gap'],i,mode,side,p,d,aim,
                        self.method!='NoBurden',bool(self.trace6.size),r['worst'],r['goal_y'],self.start])
            z=np.empty(17)
            self.kernel.refine6(array(state),dimensions(self.geom,lo,hi),len(self.tracks),self.tracks,args,z,self.trace6)
            report.update(zip('extra6 added_index6 g6 urgent6 first6 dx6 aim6 brake_dv6 brake_peak6 road6 other6 focus6 ref_dv6 ref_peak6 ref_sep6'.split(),z[2:]))
            r['n_eval']+=z[2]
            if z[3]>0:
                report['accepted6']=1.
                if mode==2 and self.locked is None:
                    self.locked=list(self.memory)[i],side,z[8],1
                self.previous=tuple(z[:2]);self.goal=z[8]
                action=z[:2].copy()
        # R5 fields describe the unexecuted reference. Separate fields above
        # distinguish the final command, selected family and new scores.
        self.start=False
        r.update(report)
        return action,r

def simulate(net,refs,method,scenario,shift,seed,cache=None,spec=None,environment=InteractiveTrafficEnv):
    with patch.dict(eval5.FLAGS,{method:64}),patch.object(eval5,'Planner5',Planner6),patch.object(eval5,'FIELDS',FIELDS):
        return eval5.simulate(net,refs,method,scenario,shift,seed,cache,spec,environment)
