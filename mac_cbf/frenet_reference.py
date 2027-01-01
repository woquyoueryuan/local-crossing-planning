"""Shared implementation of the Frenet reference for both T-ITS entry points."""
from __future__ import annotations
import math
import numpy as np

from .cem import _risk, _traffic, DT, STEPS, TIME
from .dynamics import VehicleGeometry
from .governor import desired_speed
from .road import margin as road_margin, yaw_interval


class FrenetOptimalPlanner:
    """Frenet lattice adapted from Werling et al. with feedback tracking and a strip guard."""
    HORIZONS_S = (2.0, 3.0)
    LAT_OFFSETS = (0.0, -0.8, 0.8, -1.8, 1.8, -3.55, 3.55)
    SPEED_FRACS = (0.0, 0.40, 0.70, 0.90, 1.0)

    def __init__(self, geom: VehicleGeometry):
        self.geom = geom
        self.last_u = np.zeros(2)

    @staticmethod
    def _quintic_lat(d0, dd0, dT, T, t):
        T2, T3, T4, T5 = T * T, T**3, T**4, T**5
        A = np.array([[T3, T4, T5], [3 * T2, 4 * T3, 5 * T4], [6 * T, 12 * T2, 20 * T3]])
        b = np.array([dT - d0 - dd0 * T, -dd0, 0.0])
        c3, c4, c5 = np.linalg.solve(A, b)
        y = d0 + dd0 * t + c3 * t**3 + c4 * t**4 + c5 * t**5
        dy = dd0 + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4
        ddy = 6 * c3 * t + 12 * c4 * t**2 + 20 * c5 * t**3
        dddy = 6 * c3 + 24 * c4 * t + 60 * c5 * t**2
        return y, dy, ddy, float(np.sum(dddy**2) * DT)

    @staticmethod
    def _quartic_lon(v0, a0, vT, T, t):
        T2, T3 = T * T, T**3
        # v(t) = v0 + a0*t + c2*t**2 + c3*t**3. Constrain v(T) and a(T)
        # before applying discrete control limits or the finite scoring horizon.
        A = np.array([[T2, T3], [2 * T, 3 * T2]])
        b = np.array([vT - v0 - a0 * T, -a0])
        c2, c3 = np.linalg.solve(A, b)
        a = a0 + 2 * c2 * t + 3 * c3 * t**2
        j = 2 * c2 + 6 * c3 * t
        return a, float(np.sum(j**2) * DT)

    def plan(self, ego_state, obs, preds, issued, geos, target_y, target_v, bottom, top):
        x0, y0, v0, psi0 = map(float, ego_state)
        geom = self.geom
        v_ref = min(target_v, 2.0 + desired_speed(ego_state, obs, geos, geom, target_y, target_v))
        traffic = _traffic(ego_state, preds, issued, geos, geom)

        span = max(0.0, 0.5 * (top - bottom) - geom.half_width - 0.25)
        mid = 0.5 * (top + bottom)
        y_targets = sorted(set(
            [float(np.clip(target_y, mid - span, mid + span))]
            + [float(np.clip(target_y + off, mid - span, mid + span)) for off in self.LAT_OFFSETS]
        ))
        v_targets = sorted(set([0.0] + [round(f * v_ref, 2) for f in self.SPEED_FRACS] + [round(target_v, 2)]))

        vy0 = v0 * math.sin(psi0)
        a0 = float(self.last_u[0])
        lat_bank = []
        for T in self.HORIZONS_S:
            t_eval = np.minimum(TIME, T)
            for yT in y_targets:
                yt, dyt, ddyt, j_lat = self._quintic_lat(y0, vy0, yT, T, t_eval)
                # Screen raw polynomial strip bounds before rollout (standard Werling feasibility check)
                if np.min(yt) < bottom + geom.half_width + 0.05 or np.max(yt) > top - geom.half_width - 0.05:
                    continue
                lat_bank.append((yt, dyt, ddyt, j_lat, yT))
        if not lat_bank:
            yt, dyt, ddyt, j_lat = self._quintic_lat(y0, vy0, float(np.clip(target_y, mid - span, mid + span)), 2.5, TIME)
            lat_bank.append((yt, dyt, ddyt, j_lat, float(np.clip(target_y, mid - span, mid + span))))

        lon_bank = []
        for T in self.HORIZONS_S:
            t_eval = np.minimum(TIME, T)
            for vT in v_targets:
                at, j_lon = self._quartic_lon(v0, a0, vT, T, t_eval)
                lon_bank.append((np.clip(at, -6.0, 3.5), j_lon))
        lon_bank.append((np.full(STEPS, -6.0), 0.0))

        N = len(lat_bank) * len(lon_bank)
        a_cmd = np.empty((N, STEPS))
        y_ref = np.empty((N, STEPS))
        dy_ref = np.empty((N, STEPS))
        ddy_ref = np.empty((N, STEPS))
        j_cost = np.empty(N)
        idx = 0
        for yt, dyt, ddyt, jl, _ in lat_bank:
            for at, jx in lon_bank:
                a_cmd[idx] = at; y_ref[idx] = yt; dy_ref[idx] = dyt; ddy_ref[idx] = ddyt
                j_cost[idx] = 0.08 * jl + 0.04 * jx
                idx += 1

        px = np.empty((N, STEPS)); py = np.empty((N, STEPS)); vel = np.empty((N, STEPS))
        c_arr = np.empty((N, STEPS)); s_arr = np.empty((N, STEPS))
        first_a = np.empty(N); first_om = np.empty(N)

        cx = np.full(N, x0); cy = np.full(N, y0); cv = np.full(N, v0); ch = np.full(N, psi0)
        for k in range(STEPS):
            ak = np.clip(a_cmd[:, k], np.maximum(-6.0, -cv / DT), np.minimum(3.5, (30.0 - cv) / DT))
            v_safe = np.maximum(cv, 4.0)
            # Feed-forward polynomial yaw-rate + critically damped heading/position feedback
            psi_ref = np.clip(np.arctan2(dy_ref[:, k], v_safe), -0.36, 0.36)
            om_ff = ddy_ref[:, k] / (v_safe * (1.0 + (dy_ref[:, k] / v_safe) ** 2))
            e_y = y_ref[:, k] - cy
            om_cmd = om_ff + 2.4 * (psi_ref - ch) + 0.90 * e_y / v_safe
            om_lim = np.minimum(0.65, np.minimum(cv * math.tan(0.55) / geom.wheelbase + 0.15, 4.5 / np.maximum(cv, 1.0)))
            om = np.clip(om_cmd, -om_lim, om_lim)
            if k == 0:
                first_a[:] = ak; first_om[:] = om
            v1 = cv + DT * ak; h1 = ch + DT * om
            vm = 0.5 * (cv + v1); hm = 0.5 * (ch + h1)
            cx = cx + (DT / 6.0) * (cv * np.cos(ch) + 4.0 * vm * np.cos(hm) + v1 * np.cos(h1))
            cy = cy + (DT / 6.0) * (cv * np.sin(ch) + 4.0 * vm * np.sin(hm) + v1 * np.sin(h1))
            cv, ch = v1, h1
            px[:, k], py[:, k], vel[:, k] = cx, cy, cv
            c_arr[:, k], s_arr[:, k] = np.cos(ch), np.sin(ch)

        edge = np.minimum(py - bottom, top - py) - geom.half_length * np.abs(s_arr) - geom.half_width * np.abs(c_arr)
        road_fail = (edge < 0.0).any(axis=1)
        road_pen = 2.0e4 * (edge < 0.0) + 2500.0 * np.maximum(0.28 - edge, 0.0) ** 2
        risk_vec = _risk(px, py, c_arr, s_arr, geom, traffic) if traffic is not None else np.zeros(N)
        coll_fail = risk_vec >= 1.5e4
        infeasible = road_fail | coll_fail

        cost = (
            j_cost
            + np.sum(1.6 * (py - target_y) ** 2 + 0.50 * (vel - v_ref) ** 2 + 0.45 * (vel * s_arr) ** 2 + road_pen, axis=1)
            - 3.0 * (px[:, -1] - x0)
            + 2.0 * (first_a - self.last_u[0]) ** 2
            + 2.0 * (v0 * (first_om - self.last_u[1])) ** 2
            + risk_vec
        )

        if not np.all(infeasible):
            best_i = int(np.argmin(np.where(infeasible, np.inf, cost)))
            status = "ok"
        else:
            best_i = int(np.argmin(cost))
            status = "fallback"

        # Apply straight-strip yaw guard when initially recoverable (matching Guard/Slot road containment)
        a_out = float(first_a[best_i])
        om_out = float(first_om[best_i])
        om_lim_0 = min(0.65, v0 * math.tan(0.55) / geom.wheelbase + 0.15, 4.5 / max(v0, 1.0))
        if abs(psi0) <= 0.50 and road_margin(y0, psi0, geom, bottom, top) >= 0.0:
            w_lo, w_hi = yaw_interval(y0, psi0, geom, bottom, top, om_lim_0)
            om_out = float(np.clip(om_out, w_lo, w_hi))
        u = np.array([a_out, om_out], dtype=np.float64)
        self.last_u = u.copy()
        return u, dict(n_eval=N, replanned=True, status=status)
