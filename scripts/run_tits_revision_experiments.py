from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes as ct
import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mac_cbf.branch import ARR, array, dimensions, robust_observations
from mac_cbf.cem import CEMPlanner, _risk, _rollout, _traffic, DT, KNOTS, STEPS, BLOCK, TIME, LIMITS
from mac_cbf.conformal import K as HORIZONS, Calibrator, fit_reference
from mac_cbf.dynamics import VehicleGeometry
from mac_cbf.governor import desired_speed
from mac_cbf.predictor import TrajectoryPredictor
from mac_cbf.road import margin as road_margin
from mac_cbf.scenarios import InteractiveTrafficEnv, ScenarioConfig
from mac_cbf.slot import OUT, SlotPlanner
from mac_cbf.slot4 import EXTRA, FLAGS, OUT4
from scripts import run_round3 as r3_mod

OUT_DIR = ROOT / "results" / "tits_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Isolated EnvelopeStatic C++ shared library (NEVER modifies mac_cbf/slot4.cpp)
# =============================================================================
def build_static_env_lib() -> Path:
    src = (ROOT / "mac_cbf" / "slot4.cpp").read_text()
    target = "const double rx=.05*(vx-o.vx),ry=.05*(p.v*s-o.vy);"
    replacement = "const double rx=(flags&1024)?0.:.05*(vx-o.vx),ry=(flags&1024)?0.:.05*(p.v*s-o.vy);"
    assert src.count(target) == 1, "slot4.cpp template changed"
    patched = src.replace(target, replacement)
    h = hashlib.sha256(patched.encode() + (ROOT / "mac_cbf" / "branch_rollout.cpp").read_bytes()).hexdigest()[:16]
    so_path = OUT_DIR / f"slot4_rev_{h}.so"
    if not so_path.exists():
        tmp = so_path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-Wall", "-Wextra",
             "-I", str(ROOT / "mac_cbf"), "-x", "c++", "-", "-o", str(tmp)],
            input=patched.encode(), check=True
        )
        tmp.replace(so_path)
    return so_path


class Planner4Rev(SlotPlanner):
    """Exact Planner4 wrapper supporting EnvelopeStatic (flag 64|1024) without touching frozen slot4.cpp."""
    REV_FLAGS = {**FLAGS, "EnvelopeStatic": 64 | 1024}

    def __init__(self, geom: VehicleGeometry, method: str, so_path: Path):
        super().__init__(geom, "Slot")
        lib = ct.CDLL(str(so_path))
        lib.allocate4.argtypes = [ARR, ARR, ct.c_int, ARR, ct.c_int, ARR] + [ct.c_double] * 5 + [ct.c_int, ARR, ARR]
        lib.allocate4.restype = None
        self.lib = lib
        self.flags = self.REV_FLAGS[method]
        self.trace = np.empty(0)

    def plan(self, state, obs, preds, issued, geos, y, v, lo, hi, history):
        tracks = self.observe(obs, geos)
        if issued is None or (self.flags & 16):
            sets = np.empty((0, 10))
        else:
            k, i, m = np.nonzero(issued.active)
            z = (k, i, m)
            h = issued.angle[z]
            sets = array(np.column_stack((
                np.array(HORIZONS)[k], issued.centers[z],
                np.cos(h), np.sin(h), tracks[i, 6:8], issued.axes[z], np.exp(-4 * issued.cost[i, m])
            )))
        out = np.empty(len(OUT4))
        self.lib.allocate4(
            array(state), dimensions(self.geom, lo, hi), len(tracks), tracks, len(sets), sets,
            y, v, *self.previous, y if self.goal is None else self.goal, self.flags, out, self.trace
        )
        self.previous = (float(out[0]), float(out[1]))
        self.goal = float(out[16])
        return out[:2].copy(), dict(zip(OUT4, out))


# =============================================================================
# 2. External reference planner A: Information-Theoretic MPPI (Williams et al., IEEE T-RO 2018)
# =============================================================================
MPPI_K = 384
MPPI_STD = np.array([2.6, 2.4])
MPPI_LAMBDA = 180.0
_rng_mppi = np.random.default_rng(201806)
_MPPI_BASE_NOISE = _rng_mppi.standard_normal((MPPI_K // 2, KNOTS, 2))
for _j in range(1, KNOTS):
    _MPPI_BASE_NOISE[:, _j, :] = 0.55 * _MPPI_BASE_NOISE[:, _j - 1, :] + math.sqrt(1.0 - 0.55**2) * _MPPI_BASE_NOISE[:, _j, :]
MPPI_NOISE = np.concatenate([_MPPI_BASE_NOISE, -_MPPI_BASE_NOISE], axis=0)


class MPPIPlanner:
    """Information-Theoretic Model Predictive Path Integral Control (Williams et al., IEEE T-RO 2018).

    Uses K=384 parallel stochastic RK4 rollouts over 2.4 s at every 10 Hz decision tick, sharing
    identical observations, multimodal forecasts, conformal uncertainty padding, and road limits.
    """
    def __init__(self, geom: VehicleGeometry):
        self.geom = geom
        self.U = None
        self.last = np.zeros(2)

    def _bound(self, u, v):
        lim = min(0.65, v * math.tan(0.55) / self.geom.wheelbase + 0.15, 4.5 / max(v, 1.0))
        return np.array([
            min(3.5, (30.0 - v) / DT, max(-6.0, -v / DT, float(u[0]))),
            min(lim, max(-lim, float(u[1]))),
        ])

    def plan(self, ego_state, obs, preds, issued, geos, target_y, target_v, bottom, top):
        x, y, v, psi = ego_state
        geom = self.geom
        speed = min(target_v, 2.0 + desired_speed(ego_state, obs, geos, geom, target_y, target_v))
        traffic = _traffic(ego_state, preds, issued, geos, geom)

        track = np.zeros((KNOTS, 2))
        track[:, 0] = np.clip(0.8 * (speed - v), -6.0, 3.5) * np.array([1.0, 0.7, 0.4, 0.2])
        track[:, 1] = np.clip(target_y - y - 1.8 * v * math.sin(psi), -4.5, 4.5) * np.array([1.0, 0.4, -0.3, -0.3])

        if self.U is None:
            U = track.copy()
        else:
            # Shift nominal control sequence by one tick (~1/6 knot interpolation)
            U = np.vstack([self.U[0:1] * (5.0 / 6.0) + self.U[1:2] * (1.0 / 6.0),
                           self.U[1:2] * (5.0 / 6.0) + self.U[2:3] * (1.0 / 6.0),
                           self.U[2:3] * (5.0 / 6.0) + self.U[3:4] * (1.0 / 6.0),
                           self.U[3:4]])

        # Construct K=384 perturbed trajectories (including nominal, track, and emergency brake seeds)
        eps = MPPI_STD * MPPI_NOISE
        z = np.clip(U[None, :, :] + eps, *LIMITS)
        z[0] = U
        z[1] = track
        z[2, :, 0] = -6.0
        z[2, :, 1] = np.clip(target_y - y - 1.8 * v * math.sin(psi), -4.5, 4.5) * np.array([1.0, 0.3, -0.2, 0.0])
        actual_eps = z - U[None, :, :]

        px, py, vel, h, c, s, yaw = _rollout(ego_state, z, geom)
        edge = np.minimum(py - bottom, top - py) - geom.half_length * np.abs(s) - geom.half_width * np.abs(c)
        road_viol = (edge < 0.0).any(axis=1)
        road = 2.0e4 * (edge < 0.0) + 2500.0 * np.maximum(0.28 - edge, 0.0) ** 2
        motion = 2.0 * (py - target_y) ** 2 + 0.55 * (vel - speed) ** 2 + 0.65 * (vel * s) ** 2 + road
        cost = np.sum(motion, axis=1) - 3.0 * (px[:, -1] - x) + 3.0 * (vel[:, -1] * s[:, -1]) ** 2
        changes = np.diff(z, axis=1)
        cost += (np.sum(z * z, axis=(1, 2)) + 0.9 * np.sum(changes ** 2, axis=(1, 2))
                 + 2.0 * np.sum((z[:, 0] - self.last) ** 2, axis=1))
        # Information-theoretic control-noise cross-term (Williams et al. Eq. 20)
        inv_var = 1.0 / (MPPI_STD ** 2)
        cost += 0.25 * MPPI_LAMBDA * np.sum(U[None, :, :] * inv_var * actual_eps, axis=(1, 2))
        cost += _risk(px, py, c, s, geom, traffic)

        # Softmax importance weighting
        beta = float(np.min(cost))
        w = np.exp(-np.clip((cost - beta) / MPPI_LAMBDA, 0.0, 60.0))
        w /= float(np.sum(w))
        U_new = np.clip(U + np.tensordot(w, actual_eps, axes=(0, 0)), *LIMITS)

        # Verify weighted-average trajectory safety; fall back to best safe rollout if averaging enters obstacle/road
        p_m, py_m, v_m, h_m, c_m, s_m, y_m = _rollout(ego_state, U_new[None, :, :], geom)
        edge_m = np.minimum(py_m - bottom, top - py_m) - geom.half_length * np.abs(s_m) - geom.half_width * np.abs(c_m)
        risk_m = float(_risk(p_m, py_m, c_m, s_m, geom, traffic)[0]) if traffic is not None else 0.0
        fallback = False
        if bool((edge_m < 0.0).any()) or risk_m >= 1.5e4:
            best_i = int(np.argmin(cost))
            U_new = z[best_i].copy()
            accel = (vel[best_i, 0] - v) / DT
            omega = yaw[best_i, 0]
            fallback = bool(road_viol[best_i] or cost[best_i] >= 1.5e4)
        else:
            accel = (v_m[0, 0] - v) / DT
            omega = y_m[0, 0]

        self.U = U_new
        self.last = U_new[0].copy()
        return self._bound((accel, omega), v), dict(n_eval=MPPI_K, replanned=True, status="fallback" if fallback else "ok")


# =============================================================================
# 3. Both the complete schedule and targeted reruns use the same lattice.
from mac_cbf.frenet_reference import FrenetOptimalPlanner
from mac_cbf.transfer import PerturbedTraffic, variations


def crossing_center(env, scenario, seed, replay):
    """Location used for the original R4 front reference point crossing metric."""
    if replay or scenario != "intersection_cross":
        return math.nan
    if hasattr(env, "crossing_x"):
        return float(env.crossing_x)
    if isinstance(env, PerturbedTraffic):
        return 60.0 + variations(seed)[0]
    if type(env) is InteractiveTrafficEnv:
        return 60.0
    raise ValueError(f"Unknown crossing geometry for {type(env).__name__}")


# 4. Unified Closed-Loop Episode Runner
# =============================================================================
def run_episode(net, refs, method, scenario, shift, seed, cache, spec, env_cls, so_path: Path, timing_log=None):
    if spec is not None or cache is not None: raise ValueError("Synthetic only")
    replay = False
    cfg = spec if replay else ScenarioConfig(scenario=scenario, shift=shift, seed=seed)
    env = env_cls(cfg)
    horizon = env.episode_steps if replay else cfg.episode_steps
    y, v = (cfg.target_y, cfg.target_v) if replay else (cfg.ego_target_y, cfg.ego_target_v)
    lo, hi = cfg.lane_y_min - 1.85, cfg.lane_y_max + 1.85
    state = env.ego_state.copy()
    x0, y0, _, psi0 = state

    if method in ("Slot", "Envelope", "EnvelopeStatic", "NoSweep", "FullWidth"):
        ctrl = Planner4Rev(env.geom, method, so_path)
        is_p4 = True
    elif method == "MPPI":
        ctrl = MPPIPlanner(env.geom)
        is_p4 = False
    elif method == "FrenetOpt":
        ctrl = FrenetOptimalPlanner(env.geom)
        is_p4 = False
    elif method == "CEM384":
        ctrl = CEMPlanner(env.geom, matched=True)
        is_p4 = False
    else:
        raise ValueError(method)

    cal = Calibrator("MAC", refs)
    obs = env.get_observed_agent_states()

    xs, ys, vs, psis, accs, yaws, clrs, exits, ms_tot, ms_plan, fbs, nevals = ([] for _ in range(12))
    crossing_x = crossing_center(env, scenario, seed, replay)
    pass_t = math.nan

    for t in range(horizon):
        tic = perf_counter_ns()
        if t:
            cal.observe(t, obs)
        cal.queue.pop(t - 12, None)
        preds = net.predict_batch(env.history)
        f = cal.issue(t, preds)
        geos = env.get_agent_geometries() if replay else None
        use = robust_observations(env.history)
        mid = perf_counter_ns()
        if is_p4:
            action, r = ctrl.plan(state, use, preds, f, geos, y, v, lo, hi, env.history)
        else:
            action, r = ctrl.plan(state, use, preds, f, geos, y, v, lo, hi)
        toc = perf_counter_ns()

        state, obs, info = env.step(action)
        x, py, speed, heading = state
        xs.append(x); ys.append(py); vs.append(speed); psis.append(heading)
        accs.append(float(action[0])); yaws.append(float(action[1]))
        clrs.append(float(info["min_clearance"]))
        exits.append(int(info["out_of_road"]))
        ms_tot.append((toc - tic) * 1e-6)
        ms_plan.append((toc - mid) * 1e-6)
        if "status" in r:
            fbs.append(int(r["status"] == "fallback"))
        if timing_log is not None:
            timing_log.append((t, ms_tot[-1], ms_plan[-1], r.get("n_eval", 0)))
        nevals.append(float(r.get("n_eval", 0)))
        if not replay and math.isfinite(crossing_x) and math.isnan(pass_t) and x > crossing_x + 5.0:
            pass_t = (t + 1) * 0.1
        if info["collided"]:
            break

    n = len(xs)
    collided = int(info["collided"])
    outside = int(max(exits)) if exits else 0
    event = int(bool(collided) or bool(outside))
    progress = xs[-1] - x0
    pr = progress / (horizon * 0.1 * v)
    delivered = 0.0 if event else pr
    target_err = abs(ys[-1] - y)
    goal = int((not event) and (pr >= 0.6) and (target_err <= 1.0))
    if not replay and scenario == "intersection_cross":
        pass_ok = int((not event) and math.isfinite(pass_t))
        pass_time = pass_t if pass_ok else 16.0
    else:
        pass_ok = 0
        pass_time = math.nan

    a_arr = np.asarray(accs)
    v_arr = np.asarray(vs)
    y_arr = np.asarray(ys)
    om_arr = np.asarray(yaws)
    jerk = float(np.sqrt(np.mean((np.diff(a_arr) / 0.1) ** 2))) if n > 1 else math.nan
    ay = v_arr * om_arr
    lat_jerk = float(np.sqrt(np.mean((np.diff(ay) / 0.1) ** 2))) if n > 1 else math.nan
    peak_offset = float(np.max(np.abs(y_arr - y)))

    return dict(
        method=method, scenario=scenario, shift=shift, seed=seed,
        block=int(cfg.time_block) if replay else int(seed),
        steps=n, horizon=horizon, collided=collided, outside=outside, event=event,
        near=int(min(clrs) < 0.50), min_clearance=float(min(clrs)),
        goal=goal, progress_ratio=float(pr), delivered=float(delivered),
        speed=float(np.mean(v_arr)), jerk=jerk, lat_jerk=lat_jerk,
        peak_offset=peak_offset, pass_ok=pass_ok, pass_time=float(pass_time),
        fallback_ticks=sum(fbs) if fbs else math.nan, fallback_any=int(any(fbs)) if fbs else math.nan,
        avg_ms=float(np.mean(ms_tot)), p95_ms=float(np.percentile(ms_tot, 95)),
        avg_plan_ms=float(np.mean(ms_plan)), mean_n=float(np.mean(nevals)),
    )


_G_NET = None
_G_REFS = None
_G_SO = None
_G_CACHE = None
_G_SPECS = None
_G_ENV_CLS = None


def _init_worker(so_path_str: str):
    global _G_NET, _G_REFS, _G_SO
    _G_SO = Path(so_path_str)
    _G_NET = TrajectoryPredictor(weights_path=r3_mod.MODEL / "predictor.pt")
    assert _G_NET.trained
    _G_REFS = r3_mod.references()


