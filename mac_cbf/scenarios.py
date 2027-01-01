"""Multi-scenario interactive autonomous driving benchmark with distribution shifts.

Scenarios:
  S1: highway_cutin       - Multi-lane highway with interactive cut-in vehicles
  S2: onramp_merge        - Highway on-ramp forced merging with multi-modal yield/block agents
  S3: intersection_cross  - Unsignalized 4-way intersection with orthogonal ambiguous traffic
  S4: braking_wave        - Dense highway platoon with abrupt phantom-jam emergency braking

Distribution-Shift Regimes:
  nominal          - Calm calibrated traffic matching predictor training distribution
  shift_behavioral - Mid-episode abrupt transition to aggressive tailgating/cut-in drivers
  shift_multimodal - Stochastic mid-maneuver intention reversal (yield <-> cut-in / accelerate)
  shift_sensor     - Heavy-tailed Student-t perception noise burst (adverse weather/occlusion)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal
import numpy as np

from .dynamics import VehicleGeometry, EgoLimits, step_ego_dynamics, obb_min_distance

ScenarioName = Literal[
    "highway_cutin",
    "onramp_merge",
    "intersection_cross",
    "braking_wave",
]

ShiftType = Literal[
    "nominal",
    "shift_behavioral",
    "shift_multimodal",
    "shift_sensor",
]

LANE_WIDTH = 3.7


@dataclass
class AgentState:
    """Surrounding traffic participant state and internal driver parameters."""
    agent_id: int
    px: float
    py: float
    v: float
    psi: float
    lane_y: float
    target_y: float
    v_des: float
    # IDM driver parameters
    a_max: float = 1.6
    b_comf: float = 2.0
    time_headway: float = 1.5
    s0: float = 2.5
    # Behavioral intent / maneuver state
    role: str = "cruise"  # cruise, cutin, merge_yield, merge_block, cross_straight, cross_turn, lead_brake
    trigger_time: float = 999.0
    maneuver_active: bool = False
    maneuver_switched: bool = False
    aggressiveness: float = 0.0  # 0=calm, 1=aggressive
    # Cross-traffic direction (1, 0) for highway, (0, -1)/(0, 1) for intersection
    axis: str = "x"
    direction: float = 1.0

    def as_array(self) -> np.ndarray:
        return np.array([self.px, self.py, self.v, self.psi], dtype=np.float64)


@dataclass
class ScenarioConfig:
    scenario: ScenarioName = "highway_cutin"
    shift: ShiftType = "nominal"
    dt: float = 0.1
    episode_steps: int = 160  # 16.0 seconds
    shift_start_step: int = 45  # 4.5 seconds into episode
    ego_target_v: float = 20.0
    ego_target_y: float = 0.0
    lane_y_min: float = -LANE_WIDTH
    lane_y_max: float = LANE_WIDTH
    seed: int = 0


class InteractiveTrafficEnv:
    """Closed-loop multi-agent traffic simulator with configurable distribution shifts."""

    def __init__(self, config: ScenarioConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.seed)
        self.geom = VehicleGeometry()
        self.limits = EgoLimits()
        self.step_idx = 0
        self.ego_state = np.zeros(4, dtype=np.float64)
        self.agents: list[AgentState] = []
        self.history: dict[int, list[np.ndarray]] = {}
        self.true_history: dict[int, list[np.ndarray]] = {}
        self.ego_history: list[np.ndarray] = []
        self.shift_active = False
        self.reset(config.seed)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        if seed is not None:
            self.cfg.seed = seed
        self.rng = np.random.default_rng(self.cfg.seed)
        self.sensor_rng = np.random.default_rng([self.cfg.seed, 6143])
        self.step_idx = 0
        self.shift_active = False
        self.agents = []
        self.history = {}
        self.true_history = {}
        self.ego_history = []

        sc = self.cfg.scenario
        if sc == "highway_cutin":
            self._init_highway_cutin()
        elif sc == "onramp_merge":
            self._init_onramp_merge()
        elif sc == "intersection_cross":
            self._init_intersection_cross()
        elif sc == "braking_wave":
            self._init_braking_wave()
        else:
            raise ValueError(f"Unknown scenario: {sc}")

        # Seed short initial history (5 steps backwards via constant velocity)
        for ag in self.agents:
            arr = ag.as_array()
            hist = []
            for k in range(5, 0, -1):
                t_back = k * self.cfg.dt
                hist.append(
                    np.array(
                        [
                            arr[0] - arr[2] * math.cos(arr[3]) * t_back,
                            arr[1] - arr[2] * math.sin(arr[3]) * t_back,
                            arr[2],
                            arr[3],
                        ],
                        dtype=np.float64,
                    )
                )
            hist.append(arr.copy())
            self.true_history[ag.agent_id] = [h.copy() for h in hist]
            self.history[ag.agent_id] = [h.copy() for h in hist]

        self.ego_history.append(self.ego_state.copy())
        return self.ego_state.copy(), self.get_observed_agent_states()

    def _init_highway_cutin(self) -> None:
        self.cfg.ego_target_v = 22.0
        self.cfg.ego_target_y = 0.0
        self.cfg.lane_y_min = -LANE_WIDTH
        self.cfg.lane_y_max = LANE_WIDTH
        self.ego_state = np.array([0.0, 0.0, 21.0, 0.0], dtype=np.float64)

        # Lead vehicle in ego lane
        self.agents.append(
            AgentState(
                agent_id=0,
                px=44.0 + self.rng.uniform(-4.0, 4.0),
                py=0.0,
                v=18.5 + self.rng.uniform(-1.0, 1.0),
                psi=0.0,
                lane_y=0.0,
                target_y=0.0,
                v_des=19.0,
                role="cruise",
            )
        )
        # Adjacent-lane cut-in candidates (top and bottom lanes)
        cutin_specs = [
            (1, 22.0, LANE_WIDTH, 20.5, 2.5),
            (2, 58.0, -LANE_WIDTH, 19.0, 5.2),
            (3, 95.0, LANE_WIDTH, 18.5, 8.2),
            (4, 130.0, -LANE_WIDTH, 19.5, 11.0),
            (5, -14.0, LANE_WIDTH, 23.0, 999.0),
            (6, 36.0, -LANE_WIDTH, 21.5, 999.0),
        ]
        for aid, x0, y0, v0, trig in cutin_specs:
            self.agents.append(
                AgentState(
                    agent_id=aid,
                    px=x0 + self.rng.uniform(-3.0, 3.0),
                    py=y0 + self.rng.uniform(-0.15, 0.15),
                    v=v0 + self.rng.uniform(-1.0, 1.0),
                    psi=0.0,
                    lane_y=y0,
                    target_y=y0,
                    v_des=v0,
                    role="cutin" if trig < 100.0 else "cruise",
                    trigger_time=trig + self.rng.uniform(-0.4, 0.4),
                )
            )

    def _init_onramp_merge(self) -> None:
        self.cfg.ego_target_v = 20.0
        self.cfg.ego_target_y = 0.0  # Ego starts on ramp y = -LANE_WIDTH and merges to y = 0
        self.cfg.lane_y_min = -LANE_WIDTH
        self.cfg.lane_y_max = LANE_WIDTH
        self.ego_state = np.array([0.0, -LANE_WIDTH, 17.5, 0.0], dtype=np.float64)

        # Main-lane traffic stream (some yield, some block)
        specs = [
            (0, 26.0, 0.0, 19.0, "merge_yield", 1.5),
            (1, 4.0, 0.0, 19.5, "merge_block", 2.0),
            (2, 52.0, 0.0, 18.5, "merge_yield", 5.0),
            (3, 82.0, 0.0, 19.5, "merge_block", 7.0),
            (4, 34.0, LANE_WIDTH, 21.0, "cutin", 6.0),
            (5, 72.0, LANE_WIDTH, 20.0, "cutin", 9.5),
        ]
        for aid, x0, y0, v0, role, trig in specs:
            self.agents.append(
                AgentState(
                    agent_id=aid,
                    px=x0 + self.rng.uniform(-3.0, 3.0),
                    py=y0,
                    v=v0 + self.rng.uniform(-0.8, 0.8),
                    psi=0.0,
                    lane_y=y0,
                    target_y=y0,
                    v_des=v0,
                    role=role,
                    trigger_time=trig + self.rng.uniform(-0.3, 0.3),
                )
            )

    def _init_intersection_cross(self) -> None:
        self.cfg.ego_target_v = 13.0
        self.cfg.ego_target_y = 0.0
        self.cfg.lane_y_min = -LANE_WIDTH
        self.cfg.lane_y_max = LANE_WIDTH
        # Ego drives east along y=0 toward intersection centered at x=60, y=0
        self.ego_state = np.array([0.0, 0.0, 12.0, 0.0], dtype=np.float64)

        # Cross-traffic agents along x=58..64 moving south/north, plus same-road vehicle
        cross_specs = [
            (0, 58.0, 42.0, 10.5, -0.5 * math.pi, "cross_straight", 2.5, "y", -1.0),
            (1, 62.0, -48.0, 11.0, 0.5 * math.pi, "cross_turn", 4.5, "y", 1.0),
            (2, 58.0, 78.0, 11.5, -0.5 * math.pi, "cross_straight", 6.0, "y", -1.0),
            (3, 62.0, -85.0, 10.5, 0.5 * math.pi, "cross_straight", 7.5, "y", 1.0),
            (4, 34.0, 0.0, 11.0, 0.0, "lead_brake", 5.5, "x", 1.0),
            (5, 115.0, LANE_WIDTH, 12.0, 0.0, "cutin", 9.0, "x", 1.0),
        ]
        for aid, x0, y0, v0, psi0, role, trig, axis, direction in cross_specs:
            self.agents.append(
                AgentState(
                    agent_id=aid,
                    px=x0 + self.rng.uniform(-2.0, 2.0),
                    py=y0 + self.rng.uniform(-2.0, 2.0),
                    v=v0 + self.rng.uniform(-0.8, 0.8),
                    psi=psi0,
                    lane_y=y0 if axis == "x" else x0,
                    target_y=y0 if axis == "x" else x0,
                    v_des=v0,
                    role=role,
                    trigger_time=trig + self.rng.uniform(-0.3, 0.3),
                    axis=axis,
                    direction=direction,
                )
            )

    def _init_braking_wave(self) -> None:
        self.cfg.ego_target_v = 22.0
        self.cfg.ego_target_y = 0.0
        self.cfg.lane_y_min = -LANE_WIDTH
        self.cfg.lane_y_max = LANE_WIDTH
        self.ego_state = np.array([0.0, 0.0, 21.5, 0.0], dtype=np.float64)

        # Platoon ahead + flanking vehicles blocking trivial lane escape
        specs = [
            (0, 28.0, 0.0, 21.0, "lead_brake", 3.5),
            (1, 56.0, 0.0, 21.0, "lead_brake", 2.8),
            (2, 85.0, 0.0, 20.5, "lead_brake", 7.0),
            (3, 18.0, LANE_WIDTH, 20.5, "cruise", 999.0),
            (4, 48.0, LANE_WIDTH, 20.0, "cutin", 6.2),
            (5, 22.0, -LANE_WIDTH, 21.0, "cruise", 999.0),
            (6, 62.0, -LANE_WIDTH, 19.5, "cutin", 8.5),
        ]
        for aid, x0, y0, v0, role, trig in specs:
            self.agents.append(
                AgentState(
                    agent_id=aid,
                    px=x0 + self.rng.uniform(-2.5, 2.5),
                    py=y0,
                    v=v0 + self.rng.uniform(-0.6, 0.6),
                    psi=0.0,
                    lane_y=y0,
                    target_y=y0,
                    v_des=v0,
                    role=role,
                    trigger_time=trig + self.rng.uniform(-0.3, 0.3),
                )
            )

    def _apply_distribution_shift_if_needed(self) -> None:
        if self.cfg.shift == "nominal":
            return
        if self.step_idx < self.cfg.shift_start_step:
            return
        if not self.shift_active:
            self.shift_active = True
            if self.cfg.shift == "shift_behavioral":
                for ag in self.agents:
                    ag.aggressiveness = 1.0
                    ag.time_headway = 0.55
                    ag.a_max = 3.2
                    ag.b_comf = 4.5
                    if ag.role == "cruise" and self.rng.random() < 0.45:
                        ag.role = "cutin"
                        ag.trigger_time = self.step_idx * self.cfg.dt + self.rng.uniform(0.3, 2.5)
            elif self.cfg.shift == "shift_multimodal":
                for ag in self.agents:
                    ag.aggressiveness = 0.75

    def _step_agents(self) -> None:
        t_now = self.step_idx * self.cfg.dt
        dt = self.cfg.dt
        ego_x, ego_y, ego_v, _ = self.ego_state

        for ag in self.agents:
            # Longitudinal IDM baseline
            v_ratio = (max(ag.v, 0.0) / max(ag.v_des, 1.0)) ** 4
            a_idm = ag.a_max * (1.0 - v_ratio)

            # Check closest vehicle ahead in same lane/axis
            if ag.axis == "x":
                min_gap = 1e9
                dv = 0.0
                # Check other agents
                for other in self.agents:
                    if other.agent_id == ag.agent_id or other.axis != "x":
                        continue
                    if abs(other.py - ag.py) < 2.2 and other.px > ag.px:
                        gap = other.px - ag.px - self.geom.length
                        if gap < min_gap:
                            min_gap = gap
                            dv = ag.v - other.v
                # Also react moderately to ego if ego is directly ahead
                if abs(ego_y - ag.py) < 2.2 and ego_x > ag.px:
                    gap = ego_x - ag.px - self.geom.length
                    if gap < min_gap:
                        min_gap = gap
                        dv = ag.v - ego_v

                if min_gap < 80.0:
                    s_star = ag.s0 + max(
                        0.0,
                        ag.v * ag.time_headway
                        + (ag.v * dv) / (2.0 * math.sqrt(ag.a_max * ag.b_comf)),
                    )
                    a_idm -= ag.a_max * (s_star / max(min_gap, 0.8)) ** 2

            # Scenario & shift-specific maneuvers
            lat_gain = 1.1 + 1.1 * ag.aggressiveness
            if ag.role == "cutin" and t_now >= ag.trigger_time:
                # Trigger cut-in when longitudinally near ego
                dx_to_ego = ag.px - ego_x
                if not ag.maneuver_active and -4.0 < dx_to_ego < 32.0:
                    ag.maneuver_active = True
                    ag.target_y = 0.0
                if ag.maneuver_active and self.shift_active and self.cfg.shift == "shift_behavioral":
                    # Aggressive cut-in coupled with sharper deceleration into ego's path
                    a_idm -= 2.8 if (-2.0 < dx_to_ego < 24.0) else 0.0
                if (
                    ag.maneuver_active
                    and self.shift_active
                    and self.cfg.shift == "shift_multimodal"
                    and not ag.maneuver_switched
                    and self.rng.random() < 0.14
                ):
                    # Sudden maneuver abort / swerve reversal
                    ag.maneuver_switched = True
                    ag.target_y = ag.lane_y if abs(ag.py - 0.0) > 1.0 else -ag.lane_y

            elif ag.role == "merge_yield":
                if self.shift_active and self.cfg.shift == "shift_multimodal" and t_now > ag.trigger_time and not ag.maneuver_switched:
                    # Abruptly stops yielding and accelerates to block!
                    ag.maneuver_switched = True
                    ag.role = "merge_block"
                    ag.v_des += 5.5
                elif ego_y < -0.5 and -25.0 < (ego_x - ag.px) < 15.0:
                    a_idm -= 1.2

            elif ag.role == "merge_block":
                if t_now >= ag.trigger_time and abs(ag.px - ego_x) < 25.0:
                    a_idm += 1.8 + 1.5 * ag.aggressiveness

            elif ag.role == "lead_brake":
                # Phantom jam emergency braking wave
                brake_dur = 2.6 if not (self.shift_active and self.cfg.shift == "shift_behavioral") else 3.6
                if ag.trigger_time <= t_now <= ag.trigger_time + brake_dur:
                    a_idm = -5.8 if self.shift_active and self.cfg.shift == "shift_behavioral" else -3.8

            elif ag.role in ("cross_straight", "cross_turn"):
                # Intersection cross-traffic
                dist_to_center = abs(ag.py)
                if ag.role == "cross_turn" and dist_to_center < 12.0 and not ag.maneuver_active:
                    ag.maneuver_active = True
                if (
                    self.shift_active
                    and self.cfg.shift == "shift_multimodal"
                    and not ag.maneuver_switched
                    and 5.0 < dist_to_center < 22.0
                ):
                    ag.maneuver_switched = True
                    # Sudden speed burst or unexpected turn into ego's lane
                    a_idm += 3.0 if self.rng.random() < 0.5 else -3.5
                    if ag.role == "cross_straight":
                        ag.role = "cross_turn"
                        ag.maneuver_active = True

            # Small process noise (realistic human execution jitter)
            noise_scale = 0.25 if not self.shift_active or self.cfg.shift == "shift_sensor" else (0.75 if self.cfg.shift == "shift_behavioral" else 0.45)
            a_cmd = float(np.clip(a_idm + self.rng.normal(0.0, noise_scale), -6.0, 3.8))

            # Integrate agent motion
            if ag.axis == "x":
                ey = ag.target_y - ag.py
                psi_des = float(np.clip(math.atan2(lat_gain * ey, max(ag.v, 5.0)), -0.45, 0.45))
                omega = float(np.clip(3.2 * (psi_des - ag.psi), -0.75, 0.75))
                ag.v = float(np.clip(ag.v + a_cmd * dt, 0.5, 28.0))
                ag.psi = (ag.psi + omega * dt + math.pi) % (2.0 * math.pi) - math.pi
                ag.px += ag.v * math.cos(ag.psi) * dt
                ag.py += ag.v * math.sin(ag.psi) * dt
            else:
                # Orthogonal cross-traffic, optionally turning onto ego's eastbound lane
                if ag.role == "cross_turn" and ag.maneuver_active and abs(ag.py) < 10.0:
                    psi_des = 0.0  # Turn east onto y=0
                    e_psi = (psi_des - ag.psi + math.pi) % (2.0 * math.pi) - math.pi
                    omega = float(np.clip(1.6 * e_psi, -0.7, 0.7))
                    ag.psi = (ag.psi + omega * dt + math.pi) % (2.0 * math.pi) - math.pi
                    if abs(e_psi) < 0.15:
                        ag.axis = "x"
                        ag.target_y = 0.0
                ag.v = float(np.clip(ag.v + a_cmd * dt, 0.5, 20.0))
                ag.px += ag.v * math.cos(ag.psi) * dt
                ag.py += ag.v * math.sin(ag.psi) * dt

    def get_observed_agent_states(self) -> dict[int, np.ndarray]:
        """Return observed agent states (corrupted by heavy-tailed noise under shift_sensor)."""
        obs: dict[int, np.ndarray] = {}
        for ag in self.agents:
            true_s = ag.as_array()
            if self.shift_active and self.cfg.shift == "shift_sensor":
                # Heavy-tailed Student-t (df=2.2) perception corruption + occasional multipath outlier
                # Advance nominal measurement stream identically, keeping the
                # driver process paired to the no-shift control at equal actions.
                self.rng.normal(size=4)
                pos_noise = self.sensor_rng.standard_t(df=2.2, size=2) * np.array([0.75, 0.45])
                if self.sensor_rng.random() < 0.12:
                    pos_noise += self.sensor_rng.choice([-1.0, 1.0], size=2) * np.array([1.6, 0.9])
                pos_noise = np.clip(pos_noise, -3.5, 3.5)
                v_noise = float(np.clip(self.sensor_rng.standard_t(df=2.5) * 0.95, -4.5, 4.5))
                psi_noise = float(np.clip(self.sensor_rng.normal(0.0, 0.08), -0.30, 0.30))
                obs_s = true_s + np.array([pos_noise[0], pos_noise[1], v_noise, psi_noise])
            else:
                # Mild nominal LiDAR/tracker noise
                obs_s = true_s + np.array(
                    [
                        self.rng.normal(0.0, 0.06),
                        self.rng.normal(0.0, 0.04),
                        self.rng.normal(0.0, 0.10),
                        self.rng.normal(0.0, 0.01),
                    ]
                )
            obs[ag.agent_id] = obs_s
        return obs

    def step(
        self, ego_control: np.ndarray
    ) -> tuple[np.ndarray, dict[int, np.ndarray], dict[str, float | bool]]:
        """Advance environment by one step dt."""
        self.step_idx += 1
        self._apply_distribution_shift_if_needed()

        self.ego_state = step_ego_dynamics(
            self.ego_state, ego_control, self.cfg.dt, self.limits, self.geom
        )
        self._step_agents()

        obs = self.get_observed_agent_states()
        for ag in self.agents:
            self.true_history[ag.agent_id].append(ag.as_array())
            self.history[ag.agent_id].append(obs[ag.agent_id].copy())
        self.ego_history.append(self.ego_state.copy())

        # Compute exact minimum clearance and collision status
        ego_pose = (float(self.ego_state[0]), float(self.ego_state[1]), float(self.ego_state[3]))
        min_clearance = float("inf")
        collided = False
        for ag in self.agents:
            d = obb_min_distance(
                ego_pose, (ag.px, ag.py, ag.psi), self.geom, self.geom
            )
            if d < min_clearance:
                min_clearance = d
            if d <= 1e-4:
                collided = True

        lateral_extent = (self.geom.half_length * abs(math.sin(ego_pose[2]))
                          + self.geom.half_width * abs(math.cos(ego_pose[2])))
        out_of_road = (ego_pose[1] - lateral_extent < self.cfg.lane_y_min - 0.5*LANE_WIDTH
                       or ego_pose[1] + lateral_extent > self.cfg.lane_y_max + 0.5*LANE_WIDTH)
        done = collided or (self.step_idx >= self.cfg.episode_steps)
        info = {
            "collided": collided,
            "out_of_road": out_of_road,
            "min_clearance": float(min_clearance),
            "shift_active": self.shift_active,
            "done": done,
            "true_agents": {ag.agent_id: ag.as_array() for ag in self.agents},
        }
        return self.ego_state.copy(), obs, info
