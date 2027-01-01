// Reuse the exact road projection and rigid-body support primitives.
#include "branch_rollout.cpp"
#include "conflict5.h"
namespace {
constexpr int L=35;
struct Traffic {
  Box b;
  double vx,vy,pad;
  bool crossing;
};
struct Tube {Box b;double weight;};
struct Layer {std::vector<Traffic> cars;std::vector<Tube> sets;};
struct Verdict {
  Cmd cmd{};
  double g=100.,urgent=100.,cost=0.,limited=100.,front=100.,rear=100.,time=100.,tube=100.;
  double progress=0.,goal=0.,padding=0.;
  int index=0;
  double risk=0.,reserve=100.,pass=3.6,lateral=0.,toward=0.,road=100.;
  double alt=100.,terminal=0.,late=100.;
};
}
extern "C" void allocate5(double* state,double* geom,int n,double* others,int count,double* sets,
                 double ystar,double vstar,double last_a,double last_z,double last_y,int flags,double* out,double* trace, double held,double memory,const double* approach){
    Pose init{state[0],state[1],state[2],state[3]};
    Car g{geom[0],geom[1],geom[2],geom[3],geom[4]};
    const bool advise=!(flags&1), penalize=!(flags&2);
    const bool sweep=!(flags&4),wide=flags&32;
    const bool envelope=flags&64, floor=!(flags&128), release=!(flags&256), log=flags&512;
    const bool escape=!(flags&1024), timing=!(flags&2048), surge=flags&4096;
    auto conflict=estimate(init,g,n,others,ystar,vstar,escape,timing||surge,held,memory,approach,flags&16384);
    double close=-100.,distance=100.,no_rear=0.;
    Layer model[L];
    double ref=vstar,lower=0.;
    int turns=0;
    for(int j=0;j<n;++j){
        const auto a=others+9*j;
        double x=a[0],y=a[1],v=a[2],h=a[3],acc=a[4],r=a[5],l=a[6],w=a[7];
        const double c0=std::cos(h),s0=std::sin(h);
        const bool cross=abs(s0)>.5;
        const bool recenter=a[8]<40 && c0>.82 && s0*(ystar-y)>.06;
        const bool turning=cross && abs(r)>.17 && h*r<0.;
        if(turning)++turns;
        const double dx=x-init.x;
        if(c0>.80 && abs(y-ystar)<g.w+w+.15){
            const double u=v*c0, gap=abs(dx)-g.l-l;
            if(dx>g.l+l){
                double follow=u+.48*(gap-2.-.9*u);
                ref=min(ref,max(0.,follow));
            }else if(dx< -g.l-l){
                if(gap<distance){distance=gap;close=u-init.v*std::cos(init.h);}
                lower=max(lower,u-.65*max(0.,gap-1.5-.65*u));
            }
        }
        // Propagate braking through merging vehicles. A shrinking upstream
        // gap can bind before a newly aligned leader measurably slows.
        double a0=clamp(acc,-5.5,2.);
        if(c0>.78){
          for(int q=0;q<n;++q){
            const double *p=others+9*q;
            const double d=p[0]-x-l-p[6],c1=std::cos(p[3]);
            if(c1<.85 || d<0. || d>1.5*v+5.)continue;
            double sep=p[1]-y;
            double tau=clamp(sep*s0/(v*s0*s0+1.e-5),0.,1.1);
            if(abs(sep-tau*v*s0)>w+p[7]+.45)continue;
            double closing=v*c0-p[2]*c1;
            if(closing>1. && p[4]<-.5)
                a0=min(a0,clamp(-sq(closing)/(2.*max(1.,d-.7*v-1.5))+.65*p[4],-5.5,0.));
          }
        }
        for(int k=0;k<L;++k){
            double t=dt*(k+1);
            if(turning){
                h-=clamp(h,-.1*clamp(abs(r)*1.2,.42,.72),.1*clamp(abs(r)*1.2,.42,.72));
            }else if(recenter){
                double want=clamp(std::atan2(2.*(ystar-y),max(v,3.)),-.4,.4);
                h+=clamp(.45*(want-h),-.085,.085);
            }else if(!cross && c0>.75 && t>.6){
                h*=.84;
            }
            double c=std::cos(h),s=std::sin(h);
            double v1=max(0.,v+dt*a0*(t<=1.2?1.:0.));
            x+=.05*(v+v1)*c; y+=.05*(v+v1)*s;v=v1;
            double pad=cross?min(.44,.11+.105*t):0.;
            model[k].cars.push_back({{x,y,c,s,l,w,0.,0.},v*c,v*s,v*pad,cross});
        }
    }
    for(int j=0;j<count;++j){
        auto a=sets+10*j;
        model[int(a[0])-1].sets.push_back({{a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8]},a[9]});
    }
    no_rear=min(vstar,ref);
    const double demand=min(vstar,max(ref,lower));
    const double acc=clamp(.95*((advise?demand:no_rear)-init.v),-6.,3.5);
    const double guide=clamp(acc,last_a-.5,last_a+.5);
    double goals[]={ystar,init.y,ystar-.7,ystar+.7,ystar-1.8,ystar+1.8,ystar-3.55,ystar+3.55};
    const double inputs[]={guide,acc,-6.,-3.,-1.5,0.,1.5,3.5};
    const double suffix[]={-6.,-2.,0.,1.5,3.5,acc};
    // Release only adds candidates. The unmodified Slot decision remains in the set.
    double limit=vstar;
    if(envelope && release){

    double cap=vstar;
    const double c=std::cos(init.h),s=std::sin(init.h);
    const double ex=g.l*abs(c)+g.w*abs(s), ey=g.l*abs(s)+g.w*abs(c);
    for(int j=0;j<n;++j){
        const auto obs=others+9*j;
        if(obs[0]>=init.x || abs(std::sin(obs[3]))>.5)continue;
        for(int k=0;k<L;++k){
            const Traffic &o=model[k].cars[j];
            const Box &b=o.b;
            if(b.c<=.75 || abs(b.y-init.y)-ey-abs(b.s)*b.l-abs(b.c)*b.w>=.55)continue;
            const double trial_x=init.x+dt*(k+1)*init.v*c;
            const double gap_x=trial_x-b.x-ex-abs(b.c)*b.l-abs(b.s)*b.w;
            const double diff=5.*(std::sqrt(1.21+.4*max(0.,gap_x-1.45))-1.1);
            cap=max(cap,o.vx-diff);
        }
    }
    cap=min({30.,vstar+3.5,cap});
        limit=cap;
    }
    double rear_limit=limit;
    if(surge && conflict.deadline) limit=max(limit,min(30.,vstar+1.5));
    Verdict pool[816];
    int used=0;
    Verdict best;best.cost=1.e20;
    int feasible=0,buffered=0,ix=0;
    // Preserve enumeration multiplicities and tie order for repeated
    // targets (e.g. narrow roads or the fixed-target ablation).
    const int ordinary=1+int(limit>vstar);
    for(int tier=0;tier<ordinary+int(conflict.side);++tier){
    const double ceiling=tier?limit:vstar;
    double unique[8]; int good[8],buffer[8],nu=0;
    int pos=-1;
    for(double aim:goals){
      ++pos;
      const bool exitpath=tier==ordinary;
      if(exitpath && pos>0)break;
      if(exitpath)aim=conflict.exit;
      const double span=max(0.,.5*(g.hi-g.lo)-g.w-.2), mid_y=.5*(g.lo+g.hi);
      aim=clamp(aim,mid_y-span,mid_y+span);
      int j=0;
      for(;j<nu && unique[j]!=aim;++j){}
      if(j<nu && !log && !exitpath){ix+=48;feasible+=good[j];buffered+=buffer[j];continue;}
      int g0=feasible,b0=buffered;
      unique[nu]=exitpath?1.e6:aim;
      for(double first:inputs){
        Pose mid{};
        Verdict common;
        for(int m=0;m<6;m++){
        double late=suffix[m];
        Verdict z;Pose p=init;z.goal=aim;z.index=ix++;
        if(m>0){z=common;z.index=ix-1;p=mid;}
        if(log && m>0)std::copy_n(trace+((ix-1-m)*L)*12,8*12,trace+((ix-1)*L)*12);
        for(int k=m>0?8:0;k<L;++k){
          double a0=k<8?first:late;
          const double a=min(a0,max(0.,(ceiling-p.v)*10.));
          double px=p.x;
          const Cmd u=step(p,g,a,exitpath?steer_target(p,aim):aim,true);
          if(conflict.deadline && p.x>=conflict.plane && z.pass==3.6)
              z.pass=.1*(k+clamp((conflict.plane-px)/max(1.e-9,p.x-px),0.,1.));
          if(conflict.deadline)z.toward+=max(0.,conflict.plane-p.x)*.1;
          if(conflict.side)z.lateral+=sq(p.y-conflict.exit);
          z.road=min(z.road,reserve_gap(p,g));
          if(k==0)z.cmd=u;
          double c=std::cos(p.h),s=std::sin(p.h),vx=p.v*c;
          double ey=g.l*abs(s)+g.w*c,ex=g.l*c+g.w*abs(s);
          double weight=1.-.62*(k+1)/L;
          double side=0.,press=0.,threat=0.,margin=100.,nominal=100.,bandgap=100.;
          for(const auto &o:model[k].cars){
             const Box &b=o.b;
             const double dx=b.x-p.x,dy=b.y-p.y;
             // Full-width strip reservation retains the longitudinal projection
             // of the same swept body while it intersects the road. The barrier
             // covers every lateral coordinate. Nominal and pressure gates below
             // are identical in all three arms.
             if(o.crossing && wide){
               const double length=b.l+o.pad;
               if(b.y+abs(b.s)*length+abs(b.c)*b.w>=g.lo &&
                  b.y-abs(b.s)*length-abs(b.c)*b.w<=g.hi){
                 const double band=abs(dx)-ex-abs(b.c)*length-abs(b.s)*b.w;
                 bandgap=min(bandgap,band);
                 z.time=min(z.time,band);
                 threat=max(threat,240.*sq(max(0.,.36-band)));
               }
             }
             if(conflict.side && conflict.observer>=0 && &o==&model[k].cars[conflict.observer]){
                const double *r=others+9*conflict.observer;
                Box through=b;
                through.x=r[0]+(k+1)*dt*r[2]*std::cos(r[3]);
                through.y=r[1];through.c=1.;through.s=0.;
                z.alt=min(z.alt,gap(p,c,s,g,through,false));
             }
             // Clip diagnostic minima at ranges irrelevant for selection.
             if(abs(dy)>ey+b.l+b.w+o.pad+4.)continue;
             double lat=abs(dy)-ey-abs(b.s)*b.l-abs(b.c)*b.w;
             double xgap=abs(dx)-ex-abs(b.c)*b.l-abs(b.s)*b.w;
             const double dg=gap(p,c,s,g,b,false);
             nominal=min(nominal,dg);
             z.g=min(z.g,dg);
             if(k>=8)z.late=min(z.late,dg);
             // Half-tick projected relative translation on every SAT axis.
             // This is a fixed-heading surrogate, not a continuous-time certificate.
             if(envelope && dg<3.){
               const double rx=.05*(vx-o.vx),ry=.05*(p.v*s-o.vy);
               const double C=abs(b.c*c+b.s*s),S=abs(b.c*s-b.s*c);
               double safe=max({abs(c*dx+s*dy)-g.l-b.l*C-b.w*S-abs(c*rx+s*ry),
                 abs(c*dy-s*dx)-g.w-b.l*S-b.w*C-abs(c*ry-s*rx),
                 abs(b.c*dx+b.s*dy)-b.l-g.l*C-g.w*S-abs(b.c*rx+b.s*ry),
                 abs(b.c*dy-b.s*dx)-b.w-g.l*S-g.w*C-abs(b.c*ry-b.s*rx)});
               margin=min(margin,safe);
             }
             if(k<8)z.urgent=min(z.urgent,dg);
             if(k==0)z.limited=min(z.limited,dg);
             double deficit=max(0.,.55-dg);
             threat=max(threat,600.*sq(deficit)+1800.*(dg<=.0001));
             side=max(side,3.*sq(max(0.,1.75-dg)));
             if(o.crossing){
                if(!sweep || wide)continue;
                // A candidate may precede or follow the crossing. The past
                // and future positions in its time band form a swept box.
                Box swept=b;
                swept.l+=o.pad;
                double band=gap(p,c,s,g,swept,false);
                bandgap=min(bandgap,band);
                z.time=min(z.time,band);
                threat=max(threat,240.*sq(max(0.,.36-band)));
             }else if(b.c>.75 && lat<.55){
                const double closing=dx>=0?vx-o.vx:o.vx-vx;
                double need=1.45+max(0.,closing)*1.1+sq(max(0.,closing))/10.+(dx>=0?.13*vx:0.);
                double free=xgap-need;
                if(dx>=0.)z.front=min(z.front,free);else z.rear=min(z.rear,free);
                if(dx>=0.||penalize)
                  press=max(press,1.55*sq(min(8.,max(0.,-free)))*clamp((.55-lat)*1.6,0.,1.));
             }
          }
          double setcost=0.;
          for(const auto &s0:model[k].sets){
             auto &b=s0.b;
             const double d=abs(b.x-p.x)+abs(b.y-p.y);
             if(d>2.*(g.l+g.w+b.l+b.w+max(b.a,b.b)+.35))continue;
             const double gapset=gap(p,c,s,g,b,true);
             z.tube=min(z.tube,gapset);
             setcost=max(setcost,s0.weight*sq(min(1.5,max(0.,.35-gapset))));
          }
          z.padding+=setcost;
          z.cost+=weight*(threat+side+press+5.*setcost)+.15*sq(p.v-vstar)+
              .29*sq(p.y-ystar)+.14*sq(p.v*s)+.042*sq(u.a)+.06*sq(u.z*p.v);
          if(envelope){
            z.reserve=min(z.reserve,margin);
            if(surge && !conflict.deadline && init.v>vstar)
              z.risk+=1.5*sq(max(0.,p.v-vstar));
            z.risk+=weight*125.*sq(max(0.,.90-margin))+.75*sq(max(0.,p.v-vstar));
          }
          if(log){
            double *f=trace+((ix-1)*L+k)*12;
            const double fields[]={p.x,p.y,p.v,p.h,u.a,u.z,nominal,bandgap,margin,press,threat,aim};
            std::copy_n(fields,12,f);
          }
          if(k==7){common=z;mid=p;}
        }
        z.progress=p.x-init.x;z.terminal=p.y;
        z.cost+= 3.*sq(p.y-ystar)+1.4*sq(p.v*std::sin(p.h)) - 5.*z.progress
            + 2.2*sq(z.cmd.a-last_a)+.8*sq(z.cmd.a-guide)+2.*sq(init.v*(z.cmd.z-last_z))
            + 1.35*sq(aim-last_y);
        if(z.g>=.35)feasible++;
        if(z.g>=.35 && z.time>=.2)buffered++;
        double s=min(.15,z.urgent),b=min(.15,best.urgent);
        if(!tier && (ix==1 || s>b || (s==b && z.cost<best.cost)))best=z;
        if(envelope)pool[used++]=z;
        }
      }
      good[nu]=feasible-g0;buffer[nu]=buffered-b0;++nu;
    }
    }
    const Verdict anchor=best;
    int admissible=0;
    for(int i=0;i<used;++i){
       const Verdict &z=pool[i];
       // Never lose first-eight-step priority or turn a clear full horizon
       // into a nominal overlap. Keep predicted displacement within 0.35 m.
       if(z.index>=384*ordinary || min(.15,z.urgent)<min(.15,anchor.urgent) || z.g<min(.0001,anchor.g))continue;
       if(floor && z.progress<anchor.progress-.35)continue;
       ++admissible;
       if(min(.15,z.urgent)>min(.15,best.urgent) ||
          (min(.15,z.urgent)==min(.15,best.urgent) && z.cost+z.risk<best.cost+best.risk))best=z;
    }
    const Verdict old=best;
    bool divert=false;
    // A speed-saturated two-sided encounter should not be met by unnecessary
    // braking. Choose an early escape only if a clear pass exists under both
    // continuation geometries. Re-test the suffix every tick, even when held.
    if(conflict.side){
       double price=1.e30;
       for(int i=0;i<used;++i){
          const auto &z=pool[i];
          if(z.index<384*ordinary || z.goal!=conflict.exit)continue;
          if(z.road<-.00001 || z.progress<old.progress-.85 ||
              z.urgent<min(.15,old.urgent) || z.g<.25 || z.alt<.25 || z.reserve<.15)continue;
          if(abs(z.terminal-conflict.exit)>.6)continue;
          double x=3.*z.lateral-25.*z.progress+1.5*sq(z.cmd.a-last_a)+z.risk+.05*z.cost;
          if(x<price){price=x;best=z;divert=true;}
       }
    }
    if(!divert && conflict.prepare && init.v<29.99){
       double price=old.cost+old.risk-40.*old.progress;
       for(int i=0;i<used;++i){
          const auto &z=pool[i];
          if(z.index>=384*ordinary || z.progress<old.progress || z.urgent<min(.15,old.urgent) ||
              z.g<min(old.g,.55) || z.reserve<min(.6,old.reserve) || z.cmd.a<old.cmd.a)continue;
          double x=z.cost+z.risk-40.*z.progress;
          if(x<price){price=x;best=z;}
       }
    }
    if(timing && conflict.deadline && !divert){
       // Prioritize arrival for trajectories that retain sufficient nominal,
       // relative-motion and swept clearance. Integrate distance-to-plane
       // for continuity when the plane is beyond the 35-step look-ahead.
       auto objective=[&](const Verdict &z){
          return z.cost+z.risk+25.*z.toward+80.*z.pass;
       };
       double price=objective(best);
       for(int i=0;i<used;++i){
          const auto &z=pool[i];
          if(z.index>=384*ordinary || z.urgent<min(.15,old.urgent) || z.g<min(.9,old.g) ||
             z.reserve<min(.72,old.reserve) || z.time<min(.24,old.time) ||
             z.g<.5 || z.reserve<.4 || z.progress<old.progress-.05 ||
             z.pass>old.pass+.001 || z.toward>old.toward+.001)continue;
          double x=objective(z);
          if(x<price){price=x;best=z;}
       }
    }
    // After an evacuation, prefer a screened return over a
    // persistent lateral detour. Do not change the near-term order gate.
    if(memory<0. && !conflict.side && !conflict.deadline && abs(init.y-ystar)>1.){
       double loss=best.cost+best.risk+40.*sq(best.terminal-ystar);
       for(int i=0;i<used;++i){
          const auto &z=pool[i];
          if(z.g<.95 || z.reserve<.70 || z.urgent<min(.15,old.urgent) ||
              z.progress<old.progress-.65 || abs(z.terminal-ystar)>=abs(old.terminal-ystar))continue;
          const double x=z.cost+z.risk+40.*sq(z.terminal-ystar);
          if(x<loss){loss=x;best=z;}
       }
    }
    out[36]=conflict.clock;out[37]=conflict.side;out[38]=divert;out[39]=conflict.deadline;
    out[40]=conflict.plane-init.x;out[41]=old.index;out[42]=old.progress;out[43]=old.urgent;
    out[44]=old.g;out[45]=old.reserve;out[46]=old.time;out[47]=old.pass;out[48]=best.pass;
    out[49]=best.alt;out[50]=conflict.prepare;out[51]=conflict.exit;
    out[52]=old.cmd.a!=best.cmd.a || old.cmd.z!=best.cmd.z;
    out[53]=rear_limit;out[54]=best.road;
    out[0]=best.cmd.a;out[1]=best.cmd.z;out[2]=best.urgent;out[3]=feasible;out[4]=buffered;
    out[5]=min(.35,best.tube);out[6]=0.;out[7]=reserve_gap(init,g);out[8]=best.index;
    out[9]=-best.cost;out[10]=best.limited;out[11]=ix;out[12]=guide;out[13]=best.front;
    out[14]=best.rear;out[15]=best.time;out[16]=best.goal;out[17]=best.g;
    out[18]=best.progress;out[19]=best.padding;out[20]=abs(last_y-best.goal)>.01;out[21]=turns;
    out[22]=distance;out[23]=close;out[24]=ref;out[25]=lower;out[26]=demand>no_rear;
    out[27]=limit;out[28]=anchor.index;out[29]=anchor.progress;out[30]=anchor.urgent;
    out[31]=anchor.g;out[32]=best.risk;out[33]=best.reserve;out[34]=admissible;
    out[35]=best.cmd.a!=anchor.cmd.a || best.cmd.z!=anchor.cmd.z;
}
