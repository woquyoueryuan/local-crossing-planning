"""Closed-loop rollout. Candidate policies never receive ground truth or a shift ID."""
from __future__ import annotations
import math
from time import perf_counter_ns
import numpy as np
from .branch import BranchPlanner, robust_observations, VARIANTS
from .conformal import Calibrator
from .road import margin
from .scenarios import InteractiveTrafficEnv,ScenarioConfig

FIELDS=['x','y','v','psi','a','yaw','clearance','exit','road_gap','n_eval','ms','plan_ms',
        'worst','viable','full','tube','split','reserve','fallback','slack','debt','charge',
        'index','quality','prefix','partners','acc_ref','front','rear','window','goal_y','min_gap','base_gain','padded','changes','turns']
def simulate(net,refs,method,scenario,shift,seed,cache=None,spec=None,environment=InteractiveTrafficEnv):
    if spec is not None or cache is not None: raise ValueError("Synthetic only")
    replay=False
    cfg=spec if replay else ScenarioConfig(scenario=scenario,shift=shift,seed=seed)
    env=environment(cfg)
    horizon=env.episode_steps if replay else cfg.episode_steps
    y,v=(cfg.target_y,cfg.target_v) if replay else (cfg.ego_target_y,cfg.ego_target_v)
    lo,hi=cfg.lane_y_min-1.85,cfg.lane_y_max+1.85
    state=env.ego_state.copy()
    x0,y0,_,psi0=state
    road_ok=abs(psi0)<=.5 and margin(y0,psi0,env.geom,lo,hi)>=0
    new=method in ('Slot','NoRear','NoPass','NoSlot','NoFilter','NoSet')
    if new:
        from .slot import SlotPlanner
        ctrl=SlotPlanner(env.geom,method)
    else:
        raise ValueError(method)
    cal=Calibrator('StaticMM' if method=='Static' else 'MAC',refs)
    obs=env.get_observed_agent_states()
    steps=[]
    hits=total=covered_all=alive=0
    for t in range(horizon):
        tic=perf_counter_ns()
        if t:cal.observe(t,obs)
        cal.queue.pop(t-12,None)
        preds=net.predict_batch(env.history)
        f=cal.issue(t,preds)
        geos=env.get_agent_geometries() if replay else None
        use=obs if method in ('MAC','Unfiltered') else robust_observations(env.history)
        mid=perf_counter_ns()
        if new:
            action,r=ctrl.plan(state,use,preds,f,geos,y,v,lo,hi,env.history)
        toc=perf_counter_ns()
        state,obs,info=env.step(action)
        x,py,speed,heading=state
        clearance=info['min_clearance']
        width=env.geom.half_width*abs(math.cos(heading))+env.geom.half_length*abs(math.sin(heading))
        edge=min(hi-py,py-lo)-width
        if f is not None:
            truth=info['true_agents']
            points=np.array([truth[i][:2] if i in truth else (np.nan,np.nan) for i in f.ids])
            hit=f.contains(0,points)
            hits+=int(hit.sum())
            total+=int(np.isfinite(points[:,0]).sum())
            covered_all+=int(hit.all())
            alive+=1
        steps.append([x,py,speed,heading,*action,clearance,info['out_of_road'],edge,r.get('n_eval',0),
                      (toc-tic)*1e-6,(toc-mid)*1e-6,*[r.get(q,np.nan) for q in ('worst','viable','full','tube','split','reserve')],
                      r.get('status')=='fallback',r.get('slack_max',np.nan),cal.debt,cal.last_charge,
                      r.get('index',np.nan),r.get('quality',np.nan),r.get('prefix',np.nan),len(preds),
                      *[r.get(k,np.nan) for k in FIELDS[26:]]])
        if info['collided']:break
    data=np.asarray(steps,dtype=np.float64)
    d=dict(zip(FIELDS,data.T))
    n=len(data)
    event=int(bool(info['collided']) or bool(d['exit'].max()))
    progress=x-x0
    target_error=abs(py-y)
    success=int(not event and progress>=.6*horizon*.1*v and target_error<=1.)
    def avg(k):
        return d[k].mean() if np.isfinite(d[k]).all() else math.nan
    if info['collided'] and not replay:
        from .contact_geometry import _geometry_at_frame
        _,cs=_geometry_at_frame({i:(u,env.geom) for i,u in info['true_agents'].items()},-1,state,env.geom)
        info['contacts']=cs
        assert cs
    rec=dict(x0=x0,y0=y0,h0=psi0,ego_length=env.geom.length,ego_width=env.geom.width,lo=lo,hi=hi,
             method=method,scenario=scenario,shift=shift,seed=seed,
             block=cfg.time_block if replay else seed,steps=n,horizon=horizon,
             collided=int(info['collided']),outside=int(d['exit'].max()),event=event,
             min_clearance=d['clearance'].min(),near=int((d['clearance']<.50).any()),
             min_edge=d['road_gap'].min(),progress_m=progress,speed=avg('v'),target_v=v,
             target_y=y,lateral_error=target_error,goal=success,
             progress_ratio=progress/(horizon*.1*v),low_speed=(d['v']<.25*v).mean(),
             jerk=np.sqrt(np.mean((np.diff(d['a'])/.1)**2)) if n>1 else math.nan,
             worst=avg('worst'),empty=int(sum(d['viable']==0)) if method in VARIANTS else math.nan,
             tube_ok=int(sum((d['full']>0)&(d['tube']>=.35))) if method in VARIANTS and not method.endswith('NoTube') else math.nan,
             split=avg('split'),avg_ms=avg('ms'),avg_plan=avg('plan_ms'),mean_n=avg('n_eval'),
             initial_guard=int(road_ok),fallback=int(d['fallback'].sum()),hits=hits,points=total,
             all_covered=covered_all,issued=alive,directions=' '.join(str(c['direction']) for c in info.get('contacts',[])),contacts=' '.join(str(c['vid']) for c in info.get('contacts',[])))
    return rec,data
