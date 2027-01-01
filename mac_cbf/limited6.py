"""Two-lane forced approach pairs, no driver response. Distinct from the response panels."""
import math
import numpy as np
from .scenarios import AgentState,InteractiveTrafficEnv
SEEDS=tuple(range(171000,171032))
def design(seed):
    rng=np.random.default_rng([seed,6762])
    side=1 if seed%2 else -1
    v=rng.uniform(23.,29.9)
    u=rng.uniform(31.,35.5)
    onset=rng.uniform(.65,2.35)
    time=rng.uniform(3.55,5.25)
    fraction=rng.uniform(.46,.68) if seed//2%2 else rng.uniform(.78,1.08)
    gap=(u-30.)*(onset+fraction*time)+(30.-v)**2/7.
    return side,v,u,onset,time,gap,rng.uniform(-.19,.19),rng.uniform(2.3,3.9)
class Limited(InteractiveTrafficEnv):
    change=True
    def _init_highway_cutin(self):
        self.params=design(self.cfg.seed)
        s,v,u,start,T,gap,b,period=self.params
        self.cfg.lane_y_min,self.cfg.lane_y_max=sorted((0.,s*3.7))
        self.cfg.ego_target_y=3.7*s
        self.cfg.ego_target_v=30.
        self.ego_state=np.array([0.,3.7*s,v,0.])
        self.agents.extend([AgentState(0,-4.5-gap,0.,u,0.,0.,0.,u),
                            AgentState(1,63.,s*3.7,29.5,0.,3.7*s,3.7*s,29.5)])
    def _step_agents(self):
        s,v,u,start,T,gap,b,period=self.params
        t=.1*self.step_idx
        q=min(1.,max(0.,(t-start)/T)) if self.change else 0.
        a,z=self.agents
        # Smooth cycloidal transfer plus centerline tracking oscillation.
        a.px=-4.5-gap+u*t
        a.py=s*3.7*(q-math.sin(2.*math.pi*q)/(2.*math.pi))+.5*b*(1.-math.cos(2.*math.pi*t/period))
        vy=s*3.7*(1.-math.cos(2.*math.pi*q))/T+b*math.pi/period*math.sin(2.*math.pi*t/period)
        a.v=math.hypot(u,vy);a.psi=math.atan2(vy,u)
        z.px+=.1*z.v
class Cruise(Limited):
    change=False
