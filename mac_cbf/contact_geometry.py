from __future__ import annotations
import math
import numpy as np
from .dynamics import VehicleGeometry, obb_min_distance
Frame = dict[int, tuple[np.ndarray, VehicleGeometry]]

def _geometry_at_frame(
    frame: Frame, ego_id: int, ego: np.ndarray, geom: VehicleGeometry,
) -> tuple[float, list[dict]]:
    """Identify *all* actual OBB contacts in a frame, irrespective of sensor range.

    The circle bound orders candidates and can only skip vehicles already
    known to be farther than the smallest gap. Direction is relative centre
    position at the contact frame, with the original 1.5/1.85 m thresholds.
    No inference about liability, closing speed or contact normal is made.
    """
    x, y, _, psi = map(float, ego)
    c, s = math.cos(psi), math.sin(psi)
    candidates = []
    for vid, (state, other_geom) in frame.items():
        if vid == ego_id:
            continue
        d = math.hypot(state[0]-x, state[1]-y)
        candidates.append((d - geom.bounding_radius - other_geom.bounding_radius, vid))
    closest = math.inf
    contacts = []
    for lower_bound, vid in sorted(candidates):
        if lower_bound > max(closest, 1e-4):
            break
        state, other_geom = frame[vid]
        gap = obb_min_distance((x, y, psi), (state[0], state[1], state[3]), geom, other_geom)
        closest = min(closest, gap)
        if gap <= 1e-4:
            dx, dy = float(state[0])-x, float(state[1])-y
            rx, ry = c*dx + s*dy, -s*dx + c*dy
            direction = "lateral"
            if abs(ry) < 1.85:
                if rx > 1.5:
                    direction = "front"
                elif rx < -1.5:
                    direction = "rear"
            contacts.append(dict(vid=vid, rx=rx, ry=ry, direction=direction))
    return float(closest), contacts


