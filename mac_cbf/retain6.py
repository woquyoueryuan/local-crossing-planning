"""Post hoc variant with a one-sided lateral return penalty.

Build an isolated specialization of the frozen rollout. Require exactly
one match for every substitution. The original shared object and source
continue to be used for all primary and prior supplementary arms.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import hashlib,os,subprocess
from . import joint6,eval5
from .depart6 import Departure
FIELDS=joint6.FIELDS

def specialized():
    src=Path(__file__).with_name('joint6.cpp').read_text()
    edits={
        'double risk=0.,tail=0.,prio=0.,buffer=0.;':
        'double risk=0.,tail=0.,prio=0.,buffer=0.,returnRisk=0.;',
        'const double smoothgap=':'''
                if(mode==2 && i==focus && dx>=-g.l-b.l-1.35){
                    // As long as longitudinal passing is incomplete, a
                    // delayed observer may extrapolate a premature return.
                    double moved=side*(y-p.y);
                    double toward=side*p.v*s;
                    double active=clamp((moved-2.2)/.65,0.,1.);
                    double invasion=max(0.,min(moved,3.15)-moved+1.35*toward);
                    returnRisk+=active*(sq(invasion)+.25*sq(max(0.,toward)));
                }
                const double smoothgap=''',
        'if(social)e.price+=95.*e.dv+55.*sq(e.peak)+90.*e.exposure+20.*tail;':'''
        if(social && mode!=2)e.price+=95.*e.dv+55.*sq(e.peak)+90.*e.exposure+20.*tail;
        if(social && mode==2)e.price+=145.*returnRisk+20.*tail+35.*sq(max(0.,abs(dest-y)-3.65));'''
    }
    for key,replacement in edits.items():
        if src.count(key)!=1:raise RuntimeError('kernel template changed')
        src=src.replace(key,replacement)
    return src

@lru_cache(None)
def library():
    folder=Path(__file__).resolve().parent
    code=specialized().encode()
    token=hashlib.sha256(code+(folder/'branch_rollout.cpp').read_bytes()).hexdigest()[:20]
    dest=folder/'__pycache__'/('retain6-'+token+'.so')
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        tmp=dest.with_suffix('.%d.so'%os.getpid())
        subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-Wall','-Wextra','-I',str(folder),
                        '-x','c++','-','-o',str(tmp)],input=code,check=True)
        tmp.replace(dest)
    lib=ct.CDLL(str(dest))
    lib.refine6.argtypes=joint6.library6().refine6.argtypes
    lib.refine6.restype=None
    return lib

class Retain(Departure):
    def __init__(self,geom,method):
        super().__init__(geom,'Joint')
        self.kernel=library()

def simulate(net,refs,scenario,shift,seed,env):
    with patch.dict(eval5.FLAGS,{'Retain':64}),patch.object(eval5,'Planner5',Retain),patch.object(eval5,'FIELDS',FIELDS):
        return eval5.simulate(net,refs,'Retain',scenario,shift,seed,environment=env)
