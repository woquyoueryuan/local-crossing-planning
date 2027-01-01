import numpy as np

def braking_dv(acc):
    """Integral of max(0,-a) with piecewise-linear acceleration."""
    a = np.r_[0., acc]
    b = np.maximum(0., -a)
    area = .05*(b[1:]+b[:-1])
    change = (a[1:]*a[:-1] < 0.)
    area[change] = .05*(b[1:]+b[:-1])[change]**2/np.abs(np.diff(a)[change])
    return area.sum()


