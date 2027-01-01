"""Recoverable straight-road envelope for the benchmark yaw-rate model.

Only for a known straight strip, exact ego pose, fixed bounds and dt below.
No claim about other vehicles. The default soft controller does not use it.
"""
import math

SPEED, RATE, DT, ANGLE = 30., .15, .1, .50


def reserve(z):
    z=max(0.,z)
    return SPEED*(z*z/(2*RATE)+DT*z)


def margin(y,h,geom,bottom,top):
    base=geom.half_width+geom.half_length*abs(h)
    return min(y-bottom-base-reserve(-h),top-y-base-reserve(h))


def yaw_interval(y,h,geom,bottom,top,physical_limit):
    """Bisection from the constructive backup retains feasible endpoints."""
    if (abs(h)>ANGLE+1e-9 or physical_limit < RATE-1e-12
            or margin(y,h,geom,bottom,top)<-1e-8):
        raise ValueError("outside the assumed road invariant or actuation bounds")
    backup=h-math.copysign(min(abs(h),RATE*DT),h)
    def ok(z):
        available=geom.half_width+geom.half_length*max(abs(h),abs(z))
        return (available+SPEED*DT*max(0.,h,z)+reserve(z)<=top-y+1e-12 and
                available+SPEED*DT*max(0.,-h,-z)+reserve(-z)<=y-bottom+1e-12)
    def endpoint(z):
        if ok(z):
            return z
        inside=backup
        for _ in range(36):
            u=(inside+z)*.5
            if ok(u):
                inside=u
            else:
                z=u
        return inside
    low=endpoint(max(-ANGLE,h-physical_limit*DT))
    high=endpoint(min(ANGLE,h+physical_limit*DT))
    return (low-h)/DT,(high-h)/DT
