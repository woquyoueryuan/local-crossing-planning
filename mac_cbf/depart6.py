"""Post-freeze sensitivity to departure versus entry in an overlapping rear lane.

The original Joint policy remains frozen. The wrapper only vetoes a fresh
exchange when measured lateral motion is outward and the learned model
does not support an inward migration. No simulator metadata are available.
"""
import math
from unittest.mock import patch
from . import joint6
FIELDS=joint6.FIELDS

def possible(mode,tc,p):
    # A held exchange has catch6=0. A fresh search uses a positive bound.
    return (mode==2)&(tc>0.)&(p<=.52)

class Departure(joint6.Planner6):
    def detect(self,state,hist,y,v,lo,hi,rec):
        result=super().detect(state,hist,y,v,lo,hi,rec)
        mode,i,side,aim,p,d,tc=result
        if possible(mode,tc,p):
            _,b,u,q,*_=self.tracks[i]
            vy=u*math.sin(q)
            # Test with respect to the actual route centre. Near its
            # centre the arbitrary sign of the nearest road edge is unsafe.
            if (b-y)*vy>=0 and abs(vy)>.23:
                return 0,i,side,y,p,d,tc
        return result

def simulate(net,refs,method,*args,**kwargs):
    if method!='Departure':raise ValueError(method)
    with patch.object(joint6,'Planner6',Departure):
        r,z=joint6.simulate(net,refs,'Joint',*args,**kwargs)
    r['method']=method
    return r,z
