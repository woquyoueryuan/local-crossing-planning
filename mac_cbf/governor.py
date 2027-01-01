"""Causal car-following reference common to all safety filters."""
import math
from .dynamics import VehicleGeometry


def _extents(geom, heading):
    c, s = abs(math.cos(heading)), abs(math.sin(heading))
    return (geom.half_length*c + geom.half_width*s,
            geom.half_width*c + geom.half_length*s)


def desired_speed(ego_state, observations, geometries, geom, target_y, target_v):
    """Limit the nominal speed using current co-directional traffic only.

    The road tangent is +x. The lateral corridor spans the present and
    intended lane positions. This reference uses equal assumed braking
    magnitudes with a headway term. It supplies no hard safety guarantee.
    """
    x, y, _, heading = ego_state
    ex, ey = _extents(geom, heading)
    lower, upper = min(y, target_y)-ey, max(y, target_y)+ey
    default = VehicleGeometry()
    sizes = geometries or {}
    speed = float(target_v)
    brake, headway, standstill = 5., 1.5, 2.
    for i, (ox, oy, v, yaw) in observations.items():
        c = math.cos(yaw)
        if ox <= x or c < math.sqrt(.5):
            continue
        lx, ly = _extents(sizes.get(i, default), yaw)
        if oy+ly < lower or oy-ly > upper:
            continue
        gap = ox-x-ex-lx
        # Positive root of T*u + (u^2 - leader_v^2)/(2*b) = gap - s0.
        radicand = (brake*headway)**2 + (v*c)**2 + 2*brake*(gap-standstill)
        speed = min(speed, math.sqrt(max(0., radicand))-brake*headway)
    return max(0., speed)
