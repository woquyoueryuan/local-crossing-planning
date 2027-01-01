"""Held-input RK4 and oriented-rectangle clearance on complete synthetic histories."""
import numpy as np
from mac_cbf.dynamics import EgoLimits
from scripts.contacts_round3 import gaps
from scripts import run_tits_revision_experiments as rev
N = 5
DT = .1
LIMITS = EgoLimits()

def close(a, b, label):
    np.testing.assert_allclose(a, b, atol=2e-8, rtol=1e-11, equal_nan=False, err_msg=label)


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def resample(path, commands, wheelbase):
    """Vectorized RK4 for a constant command at each segment's left endpoint."""
    before = path[:-1, :4, None]
    x, y, v, h = (before[:, j] for j in range(4))
    t = DT*np.arange(1, N+1)/N
    a = np.clip(commands[:, 0:1], LIMITS.a_min, LIMITS.a_max)
    bound = np.minimum(LIMITS.omega_max, np.minimum(
        np.abs(v)/wheelbase*np.tan(LIMITS.max_steer)+.15,
        LIMITS.max_lat_accel/np.maximum(1., np.abs(v))))
    yaw = np.clip(commands[:, 1:2], -bound, bound)
    h_mid, h_end = h+yaw*(t/2.), h+yaw*t
    speed0 = np.maximum(0., v)
    speed_mid = np.maximum(0., v+a*(t/2.))
    speed_end = np.maximum(0., v+a*t)
    # For constant acceleration and yaw, RK4's k2 and k3 coincide.
    def advance(initial, trig):
        return initial+t/6.*(speed0*trig(h)+4*speed_mid*trig(h_mid)+speed_end*trig(h_end))
    points = np.stack([advance(x, np.cos), advance(y, np.sin),
                       np.clip(v+a*t, LIMITS.v_min, LIMITS.v_max), wrap(h_end)], axis=-1)
    errors = points[:, -1, :]-path[1:, :4]
    errors[:, 3] = wrap(errors[:, 3])
    close(errors, 0., "RK4 reconstruction disagrees with archived pose")
    result = np.tile(path[0], (1+N*len(commands), 1))
    result[1:, :4] = points.reshape(-1, 4)
    # Use stored endpoint bits after checking the reconstructed values.
    result[::N] = path
    return result, np.max(np.abs(errors), axis=0)


class Capture(rev.InteractiveTrafficEnv):
    def __init__(self, config):
        super().__init__(config)
        self.commands=[]
        if config.scenario=='intersection_cross':
            self.crossing_x=60.
        Capture.instance=self

    def step(self,u):
        self.commands.append(u.copy())
        return super().step(u)


def measure(env):
    n=len(env.commands)
    path=np.empty((n+1,6))
    path[:,:4]=env.ego_history
    path[:,4:]=[env.geom.half_length,env.geom.half_width]
    dense,err=resample(path,np.asarray(env.commands),env.geom.wheelbase)
    agents=np.stack([h[-n-1:] for h in env.true_history.values()],axis=1)
    diff=np.diff(agents,axis=0)
    diff[:,:,3]=wrap(diff[:,:,3])
    poses=agents[:-1,None]+diff[:,None]*(np.arange(1,6)/5.)[None,:,None,None]
    poses[:,4]=agents[1:]
    other=np.empty((n*5,len(env.agents),6))
    other[:,:,:4]=poses.reshape(-1,len(env.agents),4)
    other[:,:,4:]=path[0,4:]
    ego=np.repeat(dense[1:],len(env.agents),axis=0)
    ds=gaps(ego,other.reshape(-1,6)).reshape(n,5,-1).min(2)
    return float(ds[:,4].min()),float(ds.min()),float(max(err))


