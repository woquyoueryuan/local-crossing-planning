"""Causal high-innovation tracking and service-aware clearance scoring."""
from pathlib import Path
import math,subprocess,hashlib,os
import numpy as np

HERE=Path(__file__).resolve().parent

def change(src,key,value):
    assert src.count(key)==1,key
    return src.replace(key,value)

def family(tag):
    score,rho,w,ret,advance,sensing=tag.split('_')
    assert score in ('C','G','M') and sensing in ('F','U')
    return score,int(rho)/100,int(w),int(ret),int(advance),sensing

def build(tag,folder,source_root):
    score,rho,w,ret,advance,sensing=family(tag)
    root=Path(source_root)/'mac_cbf'
    helper=HERE.parent/'common_time'
    src=(root/'slot4.cpp').read_text()
    if score=='C':
        src='#include "common_time.h"\n'+src
        src=change(src,'margin=min(margin,safe);','''
               const double p4[]={c*dx+s*dy,c*dy-s*dx,b.c*dx+b.s*dy,b.c*dy-b.s*dx};
               const double h4[]={g.l+b.l*C+b.w*S,g.w+b.l*S+b.w*C,
                                  b.l+g.l*C+g.w*S,b.w+g.l*S+g.w*C};
               const double q4[]={c*rx+s*ry,c*ry-s*rx,b.c*rx+b.s*ry,b.c*ry-b.s*rx};
               margin=min(margin,common_minimum(p4,h4,q4,safe));''')
    elif score=='G':
        src=change(src,'margin=min(margin,safe);','margin=min(margin,dg);')
    src=change(src,'weight*125.*sq(max(0.,.90-margin))',
               f'weight*{w}.*sq(max(0.,{rho:.2f}-margin))')
    src=change(src,'z.progress=p.x-init.x;',f'''z.progress=p.x-init.x;
        if(envelope){{
            const double miss=clamp((abs(p.y-ystar)-.70)/.60,0.,1.);
            z.risk+={ret}.*miss*miss + {advance}.*max(0.,L*dt*vstar-z.progress);
        }}''')
    digest=hashlib.sha256(src.encode()+(root/'branch_rollout.cpp').read_bytes()+
                          (helper/'common_time.h').read_bytes()).hexdigest()[:16]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(tag+'_'+digest+'.so')
    if not file.exists():
        tmp=file.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC','-I',str(root),
                        '-I',str(helper),'-x','c++','-','-o',str(tmp)],input=src.encode(),check=True)
        tmp.replace(file)
    return file

def clip(x,m):return max(-m,min(m,x))

def planner_class(Base):
    class Adaptive(Base):
        def __init__(self,geom,method,so_path):
            super().__init__(geom,method,so_path)
            self.filter=family(Path(so_path).stem.rsplit('_',1)[0])[-1]=='F'
            self.timer=self.active=self.samples=self.returned=0
            Adaptive.last=self
        def plan(self,state,obs,preds,issued,geos,y,v,lo,hi,history):
            self.samples+=1
            self.recent=history
            if self.filter:
                bad=seen=0
                for i in obs:
                    a=history[i]
                    if len(a)<2:continue
                    x0,y0,v0,h0=map(float,a[-2][:4])
                    x1,y1,v1,h1=map(float,a[-1][:4])
                    dx=x1-x0-.05*(v0*math.cos(h0)+v1*math.cos(h1))
                    dy=y1-y0-.05*(v0*math.sin(h0)+v1*math.sin(h1))
                    seen+=1
                    bad+=dx*dx+dy*dy>.45**2
                self.timer=5 if seen and bad*2>=seen else max(0,self.timer-1)
            self.active+=int(self.timer>0)
            return super().plan(state,obs,preds,issued,geos,y,v,lo,hi,history)
        def observe(self,obs,geos):
            old=self.memory
            tracks=super().observe(obs,geos)
            if not self.timer:return tracks
            for j,i in enumerate(obs):
                if i not in old:continue
                x,y,v,h,a,r,age=old[i]
                X,Y,V,H=map(float,self.recent[i][-1][:4])
                vp=max(0.,v+.1*a)
                hp=h+.1*r
                xp=x+.05*(v*math.cos(h)+vp*math.cos(hp))
                yp=y+.05*(v*math.sin(h)+vp*math.sin(hp))
                dx=clip(X-xp,1.35)
                dy=clip(Y-yp,.8)
                dv=clip(V-vp,1.7)
                dh=clip(math.remainder(H-hp,2*math.pi),.135)
                c,s=math.cos(hp),math.sin(hp)
                along=c*dx+s*dy
                across=-s*dx+c*dy
                x=xp+.13*dx
                y=yp+.13*dy
                v=max(0.,vp+.21*dv+.085*along)
                h=math.remainder(hp+.13*dh+.017*across,2*math.pi)
                a=max(-6.,min(3.,.83*a+.27*dv+.08*along))
                r=clip(.48*r+.20*dh,.6)
                age=0 if abs(math.sin(h))>.6 else min(100,age+1)
                self.memory[i]=(x,y,v,h,a,r,age)
                tracks[j,:6]=x,y,v,h,a,r
                tracks[j,8]=age
            return tracks
    return Adaptive
