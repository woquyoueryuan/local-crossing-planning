"""Vehicle dynamics, geometry, exact collision/clearance checks, and nominal controllers."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class VehicleGeometry:
    """Standard passenger vehicle footprint parameters (meters)."""
    length: float = 4.5
    width: float = 2.0
    wheelbase: float = 2.8

    @property
    def half_length(self) -> float:
        return 0.5 * self.length

    @property
    def half_width(self) -> float:
        return 0.5 * self.width

    @property
    def bounding_radius(self) -> float:
        # Tight 2-circle / circumscribed effective radius for circular ego approximation
        return 0.5 * math.hypot(self.length, self.width)

    @property
    def lateral_radius(self) -> float:
        return 0.5 * self.width


@dataclass
class EgoLimits:
    """Physical actuation and kinematic limits for the ego vehicle."""
    v_min: float = 0.0
    v_max: float = 30.0
    a_min: float = -6.0
    a_max: float = 3.5
    omega_min: float = -0.65
    omega_max: float = 0.65
    max_steer: float = 0.55
    max_lat_accel: float = 4.5


def step_ego_dynamics(
    state: np.ndarray,
    control: np.ndarray,
    dt: float,
    limits: EgoLimits = EgoLimits(),
    geom: VehicleGeometry = VehicleGeometry(),
) -> np.ndarray:
    """RK4 integration of kinematic bicycle / unicycle model:
    state = [px, py, v, psi], control = [a, omega].
    """
    a = float(np.clip(control[0], limits.a_min, limits.a_max))
    v_curr = float(state[2])
    # Enforce steering & lateral acceleration feasibility on yaw rate
    max_omega_steer = (abs(v_curr) / geom.wheelbase) * math.tan(limits.max_steer) + 0.15
    max_omega_lat = limits.max_lat_accel / max(abs(v_curr), 1.0)
    omega_bound = min(limits.omega_max, max_omega_steer, max_omega_lat)
    omega = float(np.clip(control[1], -omega_bound, omega_bound))

    def deriv(s: np.ndarray) -> np.ndarray:
        v = max(float(s[2]), 0.0)
        psi = float(s[3])
        return np.array([v * math.cos(psi), v * math.sin(psi), a, omega], dtype=np.float64)

    k1 = deriv(state)
    k2 = deriv(state + 0.5 * dt * k1)
    k3 = deriv(state + 0.5 * dt * k2)
    k4 = deriv(state + dt * k3)
    nxt = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    nxt[2] = float(np.clip(nxt[2], limits.v_min, limits.v_max))
    # Wrap heading to [-pi, pi]
    nxt[3] = (nxt[3] + math.pi) % (2.0 * math.pi) - math.pi
    return nxt


def get_ego_acceleration_matrix(state: np.ndarray) -> np.ndarray:
    """Returns G(x) such that ddot_p = G(x) @ [a, omega]^T."""
    v = float(state[2])
    psi = float(state[3])
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -v * s], [s, v * c]], dtype=np.float64)


def get_ego_velocity(state: np.ndarray) -> np.ndarray:
    """Returns dot_p = [v cos(psi), v sin(psi)]."""
    v = float(state[2])
    psi = float(state[3])
    return np.array([v * math.cos(psi), v * math.sin(psi)], dtype=np.float64)


def obb_corners(
    px: float,
    py: float,
    psi: float,
    length: float = 4.5,
    width: float = 2.0,
) -> np.ndarray:
    """Return 4x2 array of oriented bounding box corners in world coordinates."""
    hl, hw = 0.5 * length, 0.5 * width
    local = np.array(
        [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64
    )
    c, s = math.cos(psi), math.sin(psi)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.array([px, py], dtype=np.float64)


def obb_min_distance(
    pose1: tuple[float, float, float],
    pose2: tuple[float, float, float],
    geom1: VehicleGeometry = VehicleGeometry(),
    geom2: VehicleGeometry = VehicleGeometry(),
) -> float:
    """Exact minimum Euclidean clearance between two oriented rectangles (0.0 if colliding).

    Uses Separating Axis Theorem (SAT) for fast overlap check plus exact
    segment-to-segment distance when separated.
    """
    # Project the displacement and each box into the two body frames.
    # If the boxes separate, a closest pair can be chosen with a vertex
    # on at least one box. Test the eight vertex-to-box distances.
    x1, y1, t1 = pose1
    x2, y2, t2 = pose2
    dx, dy = x2 - x1, y2 - y1
    c1, s1, c2, s2 = math.cos(t1), math.sin(t1), math.cos(t2), math.sin(t2)
    x, y = dx*c1 + dy*s1, -dx*s1 + dy*c1
    u, v = -dx*c2 - dy*s2, dx*s2 - dy*c2
    c, s = c1*c2+s1*s2, c1*s2-s1*c2
    a, b, l, w = geom1.half_length, geom1.half_width, geom2.half_length, geom2.half_width
    if (abs(x) <= a + l*abs(c)+w*abs(s) and abs(y) <= b + l*abs(s)+w*abs(c)
            and abs(u) <= l + a*abs(c)+b*abs(s) and abs(v) <= w + a*abs(s)+b*abs(c)):
        return 0.0
    best = math.inf
    for i in (-1,1):
        for j in (-1,1):
            ex = max(0., abs(x + i*c*l - j*s*w) - a)
            ey = max(0., abs(y + i*s*l + j*c*w) - b)
            eu = max(0., abs(u + i*c*a + j*s*b) - l)
            ev = max(0., abs(v - i*s*a + j*c*b) - w)
            best = min(best, ex*ex + ey*ey, eu*eu + ev*ev)
    return math.sqrt(best)


def nominal_lane_controller(
    ego_state: np.ndarray,
    target_y: float,
    target_v: float,
    limits: EgoLimits = EgoLimits(),
) -> np.ndarray:
    """Smooth nominal PD lane-tracking & cruise controller returning [a_nom, omega_nom]."""
    _, py, v, psi = ego_state
    # Longitudinal cruise control
    a_nom = 0.85 * (target_v - v)
    # Lateral Stanley / pure-pursuit-like heading target
    ey = target_y - py
    lookahead_angle = math.atan2(0.45 * ey, max(v, 5.0))
    psi_des = float(np.clip(lookahead_angle, -0.35, 0.35))
    e_psi = (psi_des - psi + math.pi) % (2.0 * math.pi) - math.pi
    omega_nom = 2.4 * e_psi
    return np.array(
        [
            float(np.clip(a_nom, limits.a_min, limits.a_max)),
            float(np.clip(omega_nom, limits.omega_min, limits.omega_max)),
        ],
        dtype=np.float64,
    )
