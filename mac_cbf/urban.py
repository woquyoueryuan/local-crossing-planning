"""Independent synthetic cross-traffic validation, with paired response modes.

Only the traffic generator knows the paths. The controller sees the usual
InteractiveTrafficEnv histories and an eastbound ego with a fixed lane goal.
This module does not generate training data, fitted parameters or map inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .scenarios import AgentState, InteractiveTrafficEnv, LANE_WIDTH, ScenarioConfig

_DT = .1
_MAX_DELAY = 1.1
_DURATION = 4.5
_GRID = np.linspace(0., 1., 4097)
_PHI = (.5*math.pi)*_GRID**2*(3.-2.*_GRID)


def _integral(samples):
    return np.r_[0., np.cumsum(.5*(samples[1:]+samples[:-1]))/(_GRID.size-1)]


# Tangent angle follows a smoothstep in normalized arc length. Integrating
# its unit tangent gives a 90-degree transition with zero endpoint curvature.
_FORWARD = _integral(np.cos(_PHI))
_SIDE = _integral(np.sin(_PHI))
_ARM = float(_FORWARD[-1])


@dataclass(frozen=True)
class _Path:
    x: float                 # longitudinal coordinate of the incoming lane
    direction: int           # +1 northbound, -1 southbound
    turn: int                # +1 left, -1 right, 0 straight
    speed: float             # free speed along the path
    phase: float             # time at y=0 or at the midpoint of the turn
    length: float            # turn arc length
    departure_y: float
    delay: float             # maximum time lost in a single yield response

    def pose(self, clock):
        """Evaluate at one free-flow time or a vector of times, in seconds."""
        h = self.direction*math.pi/2
        if not self.turn:
            return (self.x+0.*clock, self.direction*self.speed*(clock-self.phase),
                    h+0.*clock)
        length = self.length
        q = .5 + self.speed*(clock-self.phase)/length
        u = np.minimum(1.,np.maximum(0.,q))
        forward = np.interp(u,_GRID,_FORWARD)+np.minimum(0.,q)
        side = np.interp(u,_GRID,_SIDE)+np.maximum(0.,q-1.)
        x = self.x-self.direction*self.turn*length*side
        y = self.departure_y+self.direction*length*(forward-_ARM)
        return x,y,h+self.turn*(math.pi/2)*u*u*(3.-2.*u)

    def state(self, now, onset):
        """A one-time smooth delay uses neither a future ego pose nor a label."""
        if onset is None:
            pose = self.pose(now)
            v = self.speed
        else:
            z = min(1.,max(0.,(now-onset)/_DURATION))
            lag = self.delay*z**3*(10.+z*(-15.+6.*z))
            v = self.speed*(1.-self.delay/_DURATION*30.*z*z*(1.-z)**2)
            pose = self.pose(now-lag)
        return float(pose[0]),float(pose[1]),float(v),float(pose[2])


def _separated(path, centers, accepted, offsets, diameter):
    """Protect every pair for every allowable pair of independent delays.

    Each effective time lies in [t-1.1,t]. Round to the closest 0.1 s grid
    point, moving each center at most .05 times its free speed. Check every
    grid pair at most 1.2 s apart, with both circumscribed disks, rounding
    allowance and .15 m extra. No ego trajectory enters this screen.
    """
    for other, samples in accepted:
        diff = centers[:,None,:]-samples[offsets]
        limit = diameter + .5*_DT*(path.speed+other.speed)+.15
        if np.min(diff[:,:,0]**2+diff[:,:,1]**2) <= limit**2:
            return False
    return True


class UrbanTraffic(InteractiveTrafficEnv):
    """Reactive cross traffic. Pair with PassiveUrbanTraffic at the same seed."""

    def __init__(self, config: ScenarioConfig, *, reactive=True):
        if config.scenario != 'intersection_cross':
            raise ValueError('UrbanTraffic expects the intersection_cross configuration')
        if config.shift not in ('nominal','shift_sensor') or config.dt != _DT:
            raise ValueError('Use 10 Hz with nominal or shift_sensor observations')
        self.reactive = bool(reactive)
        super().__init__(config)

    def reset(self, seed=None):
        self._layout_seed = self.cfg.seed if seed is None else seed
        return super().reset(self._layout_seed)

    def _init_intersection_cross(self):
        cfg = self.cfg
        cfg.ego_target_y, cfg.ego_target_v = 0.,13.
        cfg.lane_y_min, cfg.lane_y_max = -LANE_WIDTH, LANE_WIDTH
        rng = np.random.default_rng([self._layout_seed, 15401])
        self.crossing_x = float(rng.uniform(46.,84.))
        self.ego_state = np.array([0.,0.,rng.uniform(10.,13.),0.])
        free_time = self.crossing_x/self.ego_state[2]
        half_spacing = rng.uniform(3.45,4.1)
        count = int(rng.integers(3,6))
        times = np.arange(-12,cfg.episode_steps+1)*_DT
        offsets = np.clip(np.arange(len(times))[:,None]+np.arange(-12,13),0,len(times)-1)
        # Include a straight entrant and at least one turn. Rejection is based
        # solely on conflicts among background paths, before ego simulation.
        for _ in range(64):
            accepted = []
            for j in range(count):
                for _ in range(64):
                    direction = int(rng.choice([-1,1]))
                    turn = int(rng.choice([-1,1]) if j==1 else
                               (0 if j==0 else rng.choice([-1,0,0,1])))
                    if turn:
                        length = rng.uniform(21.5,27.)
                        speed = rng.uniform(4.9,5.7)
                        phase = rng.uniform(3.25,13.)
                        # North->east uses the southern lane. South->east
                        # merges into the target lane. Westbound traffic uses
                        # the carriageway beyond the ego strip.
                        departure = (-LANE_WIDTH if direction>0 else 0.) if direction*turn<0 else 2.*LANE_WIDTH
                    else:
                        length = departure = 0.
                        speed = rng.uniform(7.,10.5)
                        phase = (rng.uniform(max(1.7,free_time-2.2),free_time+1.8)
                                 if j==0 else rng.uniform(1.7,13.))
                    path = _Path(self.crossing_x+direction*half_spacing,direction,turn,
                                 speed,phase,length,departure,rng.uniform(.7,_MAX_DELAY))
                    centers = np.column_stack(path.pose(times)[:2])
                    if _separated(path,centers,accepted,offsets,2.*self.geom.bounding_radius):
                        accepted.append((path,centers))
                        break
                else:
                    break
            if len(accepted)==count:
                break
        else:
            raise RuntimeError('Unable to place background paths without overlap')
        self._paths = tuple(accepted[j][0] for j in rng.permutation(count))
        self._onsets = [None]*count
        for i,path in enumerate(self._paths):
            x,y,v,h = path.state(0.,None)
            self.agents.append(AgentState(
                i,x,y,v,h,x,x,v,axis='y',direction=path.direction,
                role={0:'cross_straight',1:'cross_left',-1:'cross_right'}[path.turn]))

    def _yield(self, path, now):
        """Check a projected encounter from the beginning of the current hold."""
        x,y,v,h = self.ego_history[-1]
        if v < 1. or now >= path.phase:
            return False
        # Driver knows its own intended path. It assumes constant ego velocity.
        vx,vy = v*math.cos(h),v*math.sin(h)
        for j in range(7,36,4):
            dt = j*_DT
            px,py,_ = path.pose(now+dt)
            if (x+vx*dt-px)**2+(y+vy*dt-py)**2 < 5.5**2:
                return True
        return False

    def _step_agents(self):
        # The base class already integrated ego_state. The old pose in
        # ego_history is used here to ensure simultaneous reaction.
        now = (self.step_idx-1)*_DT
        for i,(ag,path) in enumerate(zip(self.agents,self._paths)):
            if self.reactive and self._onsets[i] is None and self._yield(path,now):
                self._onsets[i] = now
            ag.px,ag.py,ag.v,ag.psi = path.state(now+_DT,self._onsets[i])
            ag.maneuver_active = self._onsets[i] is not None
            if path.turn and abs(math.sin(ag.psi))<1e-12:
                ag.axis = 'x'
                ag.target_y = ag.lane_y = path.departure_y
                ag.direction = -path.direction*path.turn


class PassiveUrbanTraffic(UrbanTraffic):
    """Same initial paths and noise stream. Ignore the actions of the ego."""
    def __init__(self, config: ScenarioConfig):
        super().__init__(config, reactive=False)
