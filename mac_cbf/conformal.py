"""Issue-time prediction sets and delayed, partially revealed coverage losses.

All thresholds are saved with their forecasts. Only returned observations may
drive calibration. Simulation ground truth follows a separate evaluation path.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
import math
import numpy as np

K = (1, 3, 5, 8, 11)
KI = np.array(K) - 1
M = len(K)
P_MIN = .08
LAMBDA = .25
SHAPES = ('circle','multi','round','single')
# Shape, online policy. The same controller is used throughout.
METHODS = {
    'Det': ('circle','point'), 'Gauss': ('single','gaussian'),
    'Split': ('circle','static'), 'Iso-ACP': ('circle','fixed'),
    'FACP': ('circle','facp'), 'MAC': ('multi','ledger'),
    'Round': ('round','ledger'), 'Top1': ('single','ledger'),
    'NoLedger': ('multi','rolling'), 'Late': ('multi','late'),
    'Mean': ('multi','ledger'), 'Joint': ('multi','ledger'),
    'StaticMM': ('multi','static'), 'Immediate': ('circle','point'),
    'FACP-MM': ('multi','facp'),
}


@dataclass(slots=True)
class ConformalEllipse:
    center: np.ndarray
    heading: float
    semi_major: float
    semi_minor: float
    prob: float
    velocity: np.ndarray
    agent_id: int
    mode_idx: int
    horizon_step: int

    @property
    def area(self):
        return math.pi*self.semi_major*self.semi_minor


def geometry(probs, scales, shape):
    """Input [N,mode] and [N,mode,K,2]. Filter before computing scores."""
    multi = shape in ('multi','round')
    if multi:
        penalty = -LAMBDA*np.log(np.maximum(probs,1e-12)/probs.max(1,keepdims=True))
        penalty = np.where(probs >= P_MIN, penalty, np.inf)
    else:
        penalty = np.full(probs.shape, np.inf)
        penalty[np.arange(len(probs)), probs.argmax(1)] = 0.
    if shape in ('circle','round'):
        scales = np.ones_like(scales)
    else:
        scales = np.maximum(scales,[.20,.12])
    return penalty, scales


def scores(xy, means, cos, sin, scales, penalty):
    dx = xy[...,None,0] - means[...,0]
    dy = xy[...,None,1] - means[...,1]
    return (np.hypot((cos*dx+sin*dy)/scales[...,0],
                     (cos*dy-sin*dx)/scales[...,1])+penalty).min(axis=-1)


def fit_reference(path, alpha=.10):
    """Empirical initialization. Correlated windows imply no split-CP theorem."""
    with np.load(path) as data:
        p, scales = data['probs'].astype(float), data['scales'][:,:,KI,:]
        centers = data['means'][:,:,KI,:].transpose(2,0,1,3)
        angle = data['headings'][:,:,KI].transpose(2,0,1)
        y = data['truth'][:,KI,:].transpose(1,0,2)
    refs = {}
    for shape in SHAPES:
        penalty, sc = geometry(p, scales, shape)
        values = scores(y,centers,np.cos(angle),np.sin(angle),sc.transpose(2,0,1,3),penalty)
        rank = min(values.shape[1],math.ceil((values.shape[1]+1)*(1.-alpha)))
        refs[shape] = np.maximum(np.partition(values,rank-1,axis=1)[:,rank-1],1e-6)
    return refs


@dataclass
class Issued:
    time: int
    ids: tuple
    centers: np.ndarray
    angle: np.ndarray
    scales: np.ndarray
    cost: np.ndarray
    q: np.ndarray
    axes: np.ndarray
    active: np.ndarray
    expert: np.ndarray | None = None
    risk: np.ndarray | None = None
    flagged: bool = False
    loss: float = 0.
    observed: int = 0
    hit: int = 0
    total: int = 0
    per_k: dict = field(default_factory=dict)

    def score(self,j,points):
        angle = self.angle[j]
        return scores(points,self.centers[j],np.cos(angle),np.sin(angle),
                      self.scales[j],self.cost)

    def contains(self,j,points):
        """Direct membership of deployed, uninflated ellipses, including singletons."""
        a = self.angle[j]
        dx,dy = (points[:,None,:]-self.centers[j]).transpose(2,0,1)
        c,s = np.cos(a), np.sin(a)
        r = self.axes[j]
        # The single-point q==cost branch is geometrically well defined.
        inside = np.hypot((c*dx+s*dy)/np.maximum(r[...,0],1e-100),
                          (c*dy-s*dx)/np.maximum(r[...,1],1e-100)) <= 1.+1e-12
        return (inside & self.active[j]).any(1)

    def shapes(self,preds):
        result=[]
        for j,i,m in zip(*self.active.nonzero()):
            aid = self.ids[i]
            p = preds[aid]
            a,b = self.axes[j,i,m]
            result.append(ConformalEllipse(self.centers[j,i,m],float(self.angle[j,i,m]),
                          float(a),float(b),float(p.probs[m]),p.velocities[m,KI[j]],
                          aid,int(m),K[j]))
        return result


def forecast(t, preds, shape, q):
    ids = tuple(preds)
    seq = list(preds.values())
    probs = np.stack([p.probs for p in seq]).astype(float)
    raw = np.stack([p.scales_local for p in seq])[:,:,KI]
    cost,scale = geometry(probs,raw,shape)
    scale = scale.transpose(2,0,1,3)
    centers = np.stack([p.means for p in seq])[:,:,KI].transpose(2,0,1,3)
    angle = np.stack([p.headings for p in seq])[:,:,KI].transpose(2,0,1)
    radius = q[:,None,None] - cost
    axes = np.maximum(radius,0.)[...,None]*scale
    return Issued(t,ids,centers,angle,scale,cost,q.copy(),axes,radius>=0.)


class Calibrator:
    """One instance per episode. Call issue(t), then observe(t+1) in order."""
    gammas = np.array([.0008,.0015,.003,.005,.009,.017,.03,.05,.08,.13])

    def __init__(self, method, refs, alpha=.1, beta=.10, gain=.35):
        self.shape,self.policy = METHODS[method]
        self.beta = {'Mean':0.,'Joint':1.}.get(method,beta)
        if not 0 < alpha < 1 or not 0 <= self.beta <= 1 or not gain > 0:
            raise ValueError('Expected 0 < alpha < 1, 0 <= beta <= 1 and gain > 0.')
        self.last_observation=0
        self.alpha, self.gain = alpha, gain
        self.ref = refs[self.shape].copy()
        self.queue = {}
        self.debt = 0.
        self.scale = np.ones(M)
        self.history = [deque(maxlen=30 if self.policy=='facp' else 8) for _ in K]
        self.risks = np.full((M,len(self.gammas)),alpha)
        self.weights = np.full_like(self.risks,1/len(self.gammas))
        self.expert = np.ones_like(self.risks)
        self.last_charge = 0.

    def issue(self,t,preds):
        if t in self.queue:
            raise ValueError('duplicate issue')
        if not preds:
            return None
        if self.policy=='point':
            q = np.zeros(M)
        elif self.policy=='gaussian':
            q = np.full(M,math.sqrt(-2*math.log(self.alpha)))
        else:
            q = self.ref*(self.scale+self.debt)
        f=forecast(t,preds,self.shape,q)
        if self.policy=='facp':
            f.expert, f.risk = self.expert.copy(), self.risks.copy()
        self.queue[t]=f
        return f

    def _update_advice(self,j,values,issued):
        history = self.history[j]
        history.append(values)
        pool = np.sort(np.concatenate(history))
        if self.policy=='facp':
            # FACP-style plug-in using delayed expert errors, a shared rolling
            # pool, projected risk levels, and Fixed Share. No regret claim.
            d=values[:,None]-issued.expert[j]
            loss=np.maximum((1-self.alpha)*d,-self.alpha*d).mean(axis=0)
            w=self.weights[j]*np.exp(-.5*(loss-loss.min()))
            self.weights[j]=.95*w/w.sum()+.05/len(w)
            self.risks[j]=np.clip(self.risks[j]+self.gammas*(self.alpha-(d>0).mean(axis=0)),.005,.50)
            def quantile(r):
                return pool[np.ceil((1-r)*len(pool)).astype(int)-1]
            self.expert[j]=quantile(self.risks[j])
            self.scale[j]=quantile(self.weights[j]@self.risks[j])
        else:
            self.scale[j]=.25+.75*pool[math.ceil((1-self.alpha)*len(pool))-1]

    def observe(self,t,obs):
        """Debit every revealed miss once. A disappeared ID receives no debit.
        The loss denominator is the fixed issued cohort, including censored slots.
        """
        if t != self.last_observation+1:
            raise ValueError("Expected one return per tick in chronological order")
        self.last_observation=t
        amount=0.
        for j,k in enumerate(K):
            f=self.queue.get(t-k)
            if f is None:
                continue
            if self.policy in ('point','gaussian','static'):
                continue
            pts=np.array([obs[a][:2] if a in obs else (np.nan,np.nan) for a in f.ids])
            s=f.score(j,pts)
            s=s[np.isfinite(s)]
            if s.size:
                miss=int(np.count_nonzero(s>f.q[j]))
                f.observed+=len(s)
                increment=(1-self.beta)*miss/(len(f.ids)*M)+self.beta*int(miss>0 and not f.flagged)
                f.flagged |= miss>0
                f.loss+=increment
                if self.policy=='fixed':
                    self.scale[j]=max(.05,self.scale[j]+.15*(miss/len(s)-self.alpha))
                else:
                    self._update_advice(j,s/self.ref[j],f)
                if self.policy=='ledger':
                    amount+=increment
            if k==K[-1] and self.policy=='late':
                amount+=f.loss
        self.last_charge=amount
        if self.policy in ('ledger','late'):
            self.debt=max(0.,self.debt+self.gain*(amount-self.alpha))


def union_metrics(issued,divisions=128):
    """Grouped by issued vehicle and horizon. Midpoint quadrature for intersections.
    Returns uninflated union area, vertical span and total area of components.
    """
    if not issued:
        return np.empty((0,3))
    axes=np.concatenate([x.axes.reshape(-1,3,2) for x in issued])
    angle=np.concatenate([x.angle.reshape(-1,3) for x in issued])
    mid=np.concatenate([x.centers.reshape(-1,3,2) for x in issued])
    take=np.concatenate([x.active.reshape(-1,3) for x in issued])
    x,y=mid.transpose(2,0,1)
    a,b=axes.transpose(2,0,1)
    c,s=np.cos(angle),np.sin(angle)
    hy=np.hypot(a*s,b*c)
    span=np.where(take,y+hy,-np.inf).max(1)-np.where(take,y-hy,np.inf).min(1)
    comp=(np.pi*a*b).sum(1)
    area=comp.copy()
    if (take.sum(1)>1).any():
        hx=np.hypot(a*c,b*s)
        slope=(a*a-b*b)*s*c/np.maximum(hx*hx,1e-100)
        grid=(np.arange(divisions)+.5)/divisions
        for size in (2,3):
            for ss in combinations(range(3),size):
                ix=np.flatnonzero((hx[:,ss]>0.).all(1))
                if len(ix)==0:
                    continue
                lo=(x-hx)[ix][:,ss].max(1)
                hi=(x+hx)[ix][:,ss].min(1)
                width=np.maximum(0.,hi-lo)
                nodes=lo[:,None]+width[:,None]*grid
                lower,upper=-np.inf,np.inf
                for m in ss:
                    dx=nodes-x[ix,m,None]
                    v=y[ix,m,None]+slope[ix,m,None]*dx
                    r=(a[ix,m]*b[ix,m]/hx[ix,m])[:,None]*np.sqrt(np.maximum(0.,1.-(dx/hx[ix,m,None])**2))
                    lower=np.maximum(lower,v-r)
                    upper=np.minimum(upper,v+r)
                area[ix]+=(-1)**(size+1)*width*np.maximum(0.,upper-lower).mean(1)
        # Remove quadrature overshoot for nested/coincident components.
        area=np.clip(area,(np.pi*a*b).max(1),comp)
    return np.stack([area,span,comp],axis=1)
