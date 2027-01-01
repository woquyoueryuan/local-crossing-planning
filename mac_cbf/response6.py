"""Independent delayed rear-response model for fixed open/pass/blocked twins."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .scenarios import InteractiveTrafficEnv, AgentState

SEEDS = tuple(range(178000, 178032))
MODES = ("open", "pass", "blocked")
DT = .1
LOOK = (0., .35, .70, 1.05, 1.40, 1.75, 2.10)
RETURN = 3.6


@dataclass(frozen=True)
class Design:
    side: int
    ego: float
    speed: float
    cruise: float
    onset: float
    duration: float
    lag: float
    cue: float
    catch: float
    gap: float
    braking: float
    jerk: float
    spacing: float
    obstacle_x: float
    obstacle_v: float
    attentive: bool
    tight: bool
    blocker_ahead: bool


def design(seed):
    r = np.random.default_rng([int(seed), 736469])
    side = 1 if seed%2 else -1
    aware, tight, ahead = seed//2%2 == 0, seed//4%2 == 0, seed//8%2 == 0
    ego, u = r.uniform(23., 29.), r.uniform(30.7, 35.)
    cruise = u+r.uniform(.25, .9)
    onset, duration = r.uniform(.45, 1.65), r.uniform(3.55, 4.95)
    lag = r.uniform(.18, .44) if aware else r.uniform(.65, 1.05)
    cue = onset+duration*(r.uniform(.06, .18) if aware else r.uniform(.31, .55))
    catch = onset+duration*(r.uniform(.48, .77) if tight else r.uniform(.91, 1.20))
    t = min(catch, (30.-ego)/3.5)
    bound = ego*t+1.75*t*t+30.*(catch-t)
    gap = u*catch-bound
    speed = r.uniform(26., 31.)
    offset = r.uniform(.5, 11.5)*(1. if ahead else -1.)
    return Design(side, ego, u, cruise, onset, duration, lag, cue, catch, gap,
                  r.uniform(3.7, 5.6), r.uniform(4.8, 7.5), r.uniform(1.2, 2.4),
                  bound-speed*catch+offset, speed, aware, tight, ahead)


def migration(t, d):
    """Cycloidal migration with zero endpoint speeds and accelerations."""
    q = max(0., min(1., (t-d.onset)/d.duration))
    s = 3.7*d.side
    angle = q*math.tau
    return (s*(q-math.sin(angle)/math.tau), s*(1.-math.cos(angle))/d.duration,
            s*math.tau*math.sin(angle)/d.duration**2)


def returning(d, onset):
    """Quintic coefficients on normalized time, C2 at cancellation and completion."""
    y, v, a = migration(onset, d)
    b, c = RETURN*v, .5*RETURN**2*a
    return (y, b, c, -10.*y-6.*b-3.*c, 15.*y+8.*b+3.*c, -6.*y-3.*b-c)


def lateral(t, d, abort):
    if abort is None or t <= abort:
        return migration(t, d)[:2]
    if t >= abort+RETURN:
        return 0., 0.
    q = (t-abort)/RETURN
    a, b, c, e, f, g = returning(d, abort)
    return (a+q*(b+q*(c+q*(e+q*(f+q*g)))),
            (b+q*(2*c+q*(3*e+q*(4*f+q*5*g))))/RETURN)


def delayed(history, lag):
    """Interpolate strictly observed endpoints, then extrapolate to the decision time."""
    k = len(history)-1
    past = max(0., k-lag/DT)
    i = int(past)
    state = history[i]+(past-i)*(history[min(i+1, k)]-history[i])
    x, y, speed, h = state
    vx, vy = speed*math.cos(h), speed*math.sin(h)
    return x+(k-past)*DT*vx, y+(k-past)*DT*vy, vx, vy


class Response6(InteractiveTrafficEnv):
    """A finite preview brake model with one irreversible, optional cancellation."""
    def __init__(self, config, mode):
        if mode not in MODES or config.scenario != "highway_cutin" or config.dt != DT:
            raise ValueError("Invalid response6 scenario")
        self.mode = mode
        super().__init__(config)

    def _init_highway_cutin(self):
        d = self.design = design(self.cfg.seed)
        self.cfg.ego_target_v, self.cfg.ego_target_y = 30., d.side*3.7
        self.ego_state = np.array([0., d.side*3.7, d.ego, 0.])
        self.abort, self.vx, self.ax, self.log = None, d.speed, 0., []
        self.agents = [
            AgentState(0, -4.5-d.gap, 0., d.speed, 0., 0., 0., d.cruise),
            AgentState(1, d.obstacle_x if self.mode == "blocked" else 105.,
                       -d.side*3.7, d.obstacle_v, 0., -d.side*3.7, -d.side*3.7, d.obstacle_v)]

    def _decision(self, now):
        d, follower = self.design, self.agents[0]
        x, y, vx, vy = delayed(self.ego_history, d.lag)
        ahead, closing = x-follower.px, self.vx-vx
        gap = ahead-4.5
        intent = self.mode != "pass"
        def demand():
            if ahead <= 0. or self.vx < 17.:
                return 0., False
            maximum, unsafe = 0., False
            for t in LOOK:
                fy = (lateral(now+t, d, self.abort)[0] if intent and now >= d.cue else follower.py)
                if abs(y+t*vy-fy) > 2.18:
                    continue
                horizon = max(t, .45)
                # Minimum constant brake needed to preserve the spacing at
                # that sample. The actual command is subject to lag and jerk.
                deficit = d.spacing+closing*horizon-gap
                maximum = max(maximum, 2.*deficit/(horizon*horizon))
                if t > 0. and gap-closing*t < d.spacing+.3*max(0., closing):
                    unsafe = True
            return maximum, unsafe
        request, unsafe = demand()
        if (intent and self.abort is None and d.cue <= now < d.onset+.40*d.duration
                and unsafe and request > .35*d.braking):
            self.abort = now
            request, _ = demand()
        free = min(1.3, .8*(d.cruise-self.vx))
        return min(free, -min(request, d.braking)) if request > 0. else free

    def _step_agents(self):
        d = self.design
        follower, occupant = self.agents
        now = (self.step_idx-1)*DT
        request = self._decision(now)
        change = min(DT*d.jerk, max(-DT*d.jerk, request-self.ax))
        follower.px += DT*self.vx+DT**2*(.5*self.ax+change/6.)
        self.vx += DT*(self.ax+.5*change)
        self.ax += change
        follower.py, vy = (0., 0.) if self.mode == "pass" else lateral(now+DT, d, self.abort)
        follower.v, follower.psi = math.hypot(self.vx, vy), math.atan2(vy, self.vx)
        occupant.px += DT*occupant.v
        self.log.append((self.vx, self.ax, vy, int(self.abort is not None)))


def environment(mode):
    return lambda cfg: Response6(cfg, mode)
