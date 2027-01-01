"""Geometry and timing perturbations for out-of-template tests only."""
import numpy as np
from .scenarios import InteractiveTrafficEnv

def variations(seed):
    r=np.random.default_rng([seed,331])
    return float(r.uniform(-10,10)), r.uniform(.80,1.20,4),float(r.uniform(-6,8)),float(r.uniform(-.7,.7))

class PerturbedTraffic(InteractiveTrafficEnv):
    def _init_intersection_cross(self):
        super()._init_intersection_cross()
        dx,ts,_,_=variations(self.cfg.seed)
        for a in self.agents:
            if a.axis=='y':
                a.px+=dx
                a.target_y+=dx
                a.lane_y+=dx
                a.py*=ts[a.agent_id]

    def _init_braking_wave(self):
        super()._init_braking_wave()
        _,_,dx,dt=variations(self.cfg.seed)
        for a in self.agents:
            if a.role=='lead_brake':
                a.px+=dx
                a.trigger_time+=dt
