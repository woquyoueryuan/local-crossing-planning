"""Deterministic cross-entropy MPC comparator with open-loop control blocks.

The planner has access only to the ego state, observations, forecasts and
route references. The SAT costs use all forecast modes and are soft. Neither
mode weighting nor the capped uncertainty padding is a safety certificate.
"""
from __future__ import annotations
import math
import numpy as np

from .dynamics import VehicleGeometry
from .governor import desired_speed

DT, BLOCK, KNOTS = .1, 6, 4
STEPS = BLOCK*KNOTS
COUNT, ELITE, ROUNDS = 40, 6, 3
TIME = DT*np.arange(1, STEPS+1)
PHASE = DT*np.arange(1, BLOCK+1)
STD = np.array([3., 2.7])
LIMITS = np.array([[-6., -4.5], [3.5, 4.5]])


def _draws(count=COUNT):
    # Fixed antithetic samples are shared across decisions, independent of data.
    z = np.random.default_rng(712).standard_normal((ROUNDS, count//2, KNOTS, 2))
    for j in range(1, KNOTS):
        z[:, :, j] = .5*z[:, :, j-1] + math.sqrt(.75)*z[:, :, j]
    return np.concatenate([z, -z], axis=1)


DRAWS = _draws()
LARGE_DRAWS = _draws(128)


def _rollout(state, control, geom):
    """Vectorized 10 Hz RK4 rollout. Saturate speed at each 0.6 s block end."""
    n = len(control)
    x, y, speed, heading = state
    v = np.empty((n, STEPS+1))
    v[:, 0] = speed
    for j in range(KNOTS):
        k = j*BLOCK
        start = v[:, k]
        end = np.clip(start + BLOCK*DT*control[:, j, 0], 0., 30.)
        v[:, k+1:k+1+BLOCK] = (start[:, None] +
                               ((end-start)/(BLOCK*DT))[:, None]*PHASE)
    scale = np.maximum(1., v[:, :-1])
    lim = np.minimum(.65, v[:, :-1]*(math.tan(.55)/geom.wheelbase)+.15)
    omega = np.clip(np.repeat(control[:, :, 1], BLOCK, axis=1)/scale, -lim, lim)
    h = heading + DT*np.cumsum(omega, axis=1)
    mid = h-.5*DT*omega
    c, s = np.cos(h), np.sin(h)
    # Simpson rule is RK4 for p' = v e_psi with linear v and psi.
    def integrate(start, ends, midpoints):
        product = v[:, 1:]*ends
        prior = np.empty_like(product)
        prior[:, 0] = speed*start
        prior[:, 1:] = product[:, :-1]
        return DT/6.*np.cumsum(prior + product + 2*(v[:, 1:]+v[:, :-1])*midpoints, axis=1)
    px = x+integrate(math.cos(heading), c, np.cos(mid))
    py = y+integrate(math.sin(heading), s, np.sin(mid))
    return px, py, v[:, 1:], h, c, s, omega


def _traffic(state, preds, issued, geos, geom):
    """Skip mode-time pairs beyond the spatial support of every risk term."""
    if not preds:
        return None
    sizes = geos or {}
    default = VehicleGeometry()
    ids = list(preds)
    models = [preds[i] for i in ids]
    dims = np.array([(sizes.get(i, default).half_length, sizes.get(i, default).half_width)
                     for i in ids])
    # The predictor supplies 15 steps. Continue at the terminal velocity.
    mu = np.stack([p.means for p in models])
    theta = np.stack([p.headings for p in models])
    p = np.stack([m.probs for m in models])
    terminal = np.stack([m.velocities[:, -1] for m in models])
    extra = TIME[mu.shape[2]:] - DT*mu.shape[2]
    centers = np.concatenate((mu, mu[:, :, -1:, :] + terminal[:, :, None, :]*extra[:, None]), 2)
    # The issued transverse radii are aligned by ID, then by nearest
    # available horizon. A non-issued mode still contributes its point risk.
    radii = None
    if issued is not None:
        lookup = {i: j for j, i in enumerate(issued.ids)}
        radii = issued.axes[:, [lookup[i] for i in ids]]
    ego = state[:2]+TIME[:, None]*state[2]*np.array([math.cos(state[3]), math.sin(state[3])])
    dx, dy = np.moveaxis(centers-ego, -1, 0)
    # If all four axis gaps are below the largest soft threshold, both
    # ego-frame components are bounded by ego half-extent + other radius + 2.
    radius = np.hypot(*dims.T)+2.
    bound = np.hypot(geom.half_length+radius, geom.half_width+radius)
    # Held yaw uses the initial speed of each tick. Within a tick speed can
    # rise at most .35 m/s, so lateral acceleration <= 4.5+.35*.65, and
    # total acceleration < 8. This bound also holds for RK4 quadrature.
    reach = bound[:, None, None] + 4.*TIME**2
    i, m, k = np.nonzero(dx*dx+dy*dy <= reach*reach)
    if not len(i):
        return None
    angle = theta[i, m, np.minimum(k, theta.shape[2]-1)]
    l, w = dims[i].T
    cx, cy = centers[i, m, k].T
    pad = np.full(len(k), .45)
    if radii is not None:
        nearest = np.searchsorted([2., 4., 6.5, 9.5], k+1)
        pad += np.minimum(.85, .45*radii[nearest, i, m, 1])
    weight = p[i, m]*(1.-.45*TIME[k]/TIME[-1])
    return (k, cx, cy, np.cos(angle), np.sin(angle), l, w, pad, weight)


def _risk(px, py, c, s, geom, traffic):
    """Maximum of four signed SAT gaps is nonpositive iff the boxes touch."""
    if traffic is None:
        return 0.
    k, cx, cy, co, so, l, w, pad, weight = traffic
    dx, dy = px[:, k]-cx, py[:, k]-cy
    ce, se = c[:, k], s[:, k]
    cp, sp = abs(ce*co+se*so), abs(ce*so-se*co)
    a, b = geom.half_length, geom.half_width
    g1 = abs(dx*ce+dy*se)-a-l*cp-w*sp
    g2 = abs(dy*ce-dx*se)-b-l*sp-w*cp
    g3 = abs(dx*co+dy*so)-l-a*cp-b*sp
    g4 = abs(dy*co-dx*so)-w-a*sp-b*cp
    gap = np.maximum(np.maximum(g1, g2), np.maximum(g3, g4))
    return np.sum(weight*(2.e4*(gap <= .0001)+1200.*np.maximum(0., pad-gap)**2
                          +8.*np.maximum(0., 2.-gap)**2), axis=1)


class CEMPlanner:
    """Create one planner per episode. Replan every two environment ticks."""
    def __init__(self, geom, matched=False):
        self.matched=matched
        self.geom = geom
        self.last = np.zeros(2)
        self.warm = None
        self.pending = None

    def _bound(self, u, v):
        # Check against the current measured speed even on a reused tick.
        limit = min(.65, v*math.tan(.55)/self.geom.wheelbase+.15, 4.5/max(v, 1.))
        return np.array([min(3.5, (30.-v)/DT, max(-6., -v/DT, u[0])),
                         min(limit, max(-limit, u[1]))])

    def plan(self, ego_state, obs, preds, issued, geometries, target_y, target_v, bottom, top):
        if self.pending is not None:
            u, self.pending = self.pending, None
            return self._bound(u, ego_state[2]), dict(n_eval=0, replanned=False, cost=self.cost)
        x, y, v, psi = ego_state
        geom = self.geom
        speed = min(target_v, 2.+desired_speed(ego_state, obs, geometries, geom, target_y, target_v))
        traffic = _traffic(ego_state, preds, issued, geometries, geom)
        track = np.zeros((KNOTS, 2))
        track[:, 0] = np.clip(.8*(speed-v), -6., 3.5)*np.array([1., .7, .4, .2])
        track[:, 1] = np.clip(target_y-y-1.8*v*math.sin(psi), -4.5, 4.5)*np.array([1., .4, -.3, -.3])
        mean = track if self.warm is None else self.warm
        std = STD
        draws=LARGE_DRAWS if self.matched else DRAWS
        for iteration in range(ROUNDS):
            z = np.clip(mean+std*draws[iteration], *LIMITS)
            z[0] = mean
            if iteration == 0:
                z[1] = track
                z[2:14] = 0.
                z[2:14, :, 0] = np.repeat([-6., -3., 0., 3.5], 3)[:, None]
                turn = np.tile([0., -4.5, 4.5], 4)
                z[2:14, :, 1] = turn[:, None]*np.array([1., .3, -.85, -.45])
            else:
                z[1] = best
            px, py, vel, h, c, s, yaw = _rollout(ego_state, z, geom)
            edge = np.minimum(py-bottom, top-py)-geom.half_length*abs(s)-geom.half_width*abs(c)
            road = 2.e4*(edge < 0.) + 2500.*np.maximum(.28-edge, 0.)**2
            motion = (2.*(py-target_y)**2 + .55*(vel-speed)**2
                      + .65*(vel*s)**2 + road)
            penalty = np.sum(motion, axis=1) - 3.*(px[:, -1]-x)
            penalty += 3.*(vel[:, -1]*s[:, -1])**2
            changes = np.diff(z, axis=1)
            penalty += (np.sum(z*z, axis=(1,2))+.9*np.sum(changes**2, axis=(1,2))
                        + 2.*np.sum((z[:, 0]-self.last)**2, axis=1))
            penalty += _risk(px, py, c, s, geom, traffic)
            elite = np.argsort(penalty, kind='stable')[:(19 if self.matched else ELITE)]
            index = elite[0]
            best = z[index]
            mean = z[elite].mean(0)
            std = np.maximum(z[elite].std(0), [.35, .35])
        self.cost = float(penalty[index])
        self.warm = (2.*best + np.vstack((best[1:], best[-1:])))/3.
        self.last = best[0].copy()
        accel = (vel[index, 0]-v)/DT
        self.pending = None if self.matched else np.array([accel, yaw[index, 1]])
        return self._bound((accel, yaw[index, 0]), v), dict(n_eval=draws.shape[1]*ROUNDS,
            replanned=True, cost=self.cost)
