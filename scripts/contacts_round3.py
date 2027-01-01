import numpy as np
CONTACT=1.e-4

def relative(a, b):
    dx, dy = b[..., 0]-a[..., 0], b[..., 1]-a[..., 1]
    c, s = np.cos(a[..., 3]), np.sin(a[..., 3])
    return dx*c+dy*s, dy*c-dx*s


def tag(rx, ry):
    if abs(ry) < 1.85 and abs(rx) > 1.5:
        return "front" if rx > 0 else "rear"
    return "lateral"


def corner_distances(a, b):
    """Return a separation flag and closest squared corner-to-box distance.

    Test projections onto the two axes of a, then all four corners of b in a.
    This is independent of the simulation's sorting and collision routines.
    """
    x, y = relative(a, b)
    angle = b[:, 3]-a[:, 3]
    c, s = np.cos(angle), np.sin(angle)
    l, w = b[:, 4], b[:, 5]
    dx, dy = c*l, s*l
    ex, ey = -s*w, c*w
    sep = ((np.abs(x) > a[:, 4]+np.abs(dx)+np.abs(ex)) |
           (np.abs(y) > a[:, 5]+np.abs(dy)+np.abs(ey)))
    dist = np.full(len(a), np.inf)
    for i in (-1, 1):
        for j in (-1, 1):
            u = np.maximum(0., np.abs(x+i*dx+j*ex)-a[:, 4])
            v = np.maximum(0., np.abs(y+i*dy+j*ey)-a[:, 5])
            np.minimum(dist, u*u+v*v, out=dist)
    return sep, dist


def gaps(a, b):
    sep1, d1 = corner_distances(a, b)
    sep2, d2 = corner_distances(b, a)
    return np.where(sep1 | sep2, np.sqrt(np.minimum(d1, d2)), 0.)


