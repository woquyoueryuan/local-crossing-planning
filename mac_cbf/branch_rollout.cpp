// Finite recourse search. No episode, driver identity, future label or random seed.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
using std::min; using std::max; using std::abs; using std::clamp;
namespace {
constexpr int N=30, D=4;
constexpr double dt=.1, rate=.15;
struct Pose {double x,y,v,h;};
struct Box {double x,y,c,s,l,w,a,b;};
struct Car {double l,w,base,lo,hi;};
struct Cmd {double a,z;};
struct Score {
  double feasible, quality;
  int full=0;
  bool operator<(const Score& b) const {
    if (feasible!=b.feasible) return feasible<b.feasible;
    if(full!=b.full) return full<b.full;
    return quality<b.quality;
  }
};
double sq(double x){return x*x;}
double reserve(double v,double h){
  return h<=0 ? 0 : v*(h*h/(2*rate)+dt*h);
}
double reserve_gap(const Pose &p,const Car &g){
  return min(g.hi-p.y-reserve(p.v,p.h),p.y-g.lo-reserve(p.v,-p.h))-g.w-g.l*abs(p.h);
}
// Constructive backup keeps speed constant and reduces |h| by at most .015.
// For a proposed acceleration the backup yaw may be infeasible. Remove
// positive acceleration first. Bisection always keeps the verified side.
Cmd step(Pose &p,const Car &g,double accel,double target,bool guard){
  const double v=p.v,h=p.h;
  const double limit=min({.65,v/g.base*std::tan(.55)+.15,4.5/max(v,1.)});
  double vn=clamp(v+dt*clamp(accel,-6.,3.5),0.,30.);
  double want=clamp(std::atan2(.95*(target-p.y),max(v,5.)),-.38,.38);
  double end=h+dt*clamp(2.8*(want-h),-limit,limit);
  if(guard){
    double backup=h-clamp(h,-rate*dt,rate*dt);
    auto ok=[&](double q){
      const double w=g.w+g.l*max(abs(h),abs(q)),d=dt*max(v,vn);
      return abs(q)<=.5 && w+d*max({0.,h,q})+reserve(vn,q)<=g.hi-p.y+1e-12 &&
                           w+d*max({0.,-h,-q})+reserve(vn,-q)<=p.y-g.lo+1e-12;
    };
    if(!ok(end)){
      if(!ok(backup))vn=min(v,vn);
      if(!ok(end)){
        double L=backup,R=end;
        if(ok(L)){
          for(int j=0;j<32;++j){
            double m=.5*(L+R);
            if(ok(m))L=m;else R=m;
          }
        }
        end=L;
      }
    }
  }
  const double vm=(v+vn)*.5,hm=(h+end)*.5;
  p.x+=dt/6*(v*std::cos(h)+4*vm*std::cos(hm)+vn*std::cos(end));
  p.y+=dt/6*(v*std::sin(h)+4*vm*std::sin(hm)+vn*std::sin(end));
  p.h=end;p.v=vn;
  return {(vn-v)/dt,(end-h)/dt};
}
// Largest projection gap on four body axes. Exact sign for two rectangles,
// sufficient separation test for a center ellipse plus two rectangles.
double gap(const Pose &p,double c,double s,const Car &g,const Box &o,bool uncertain){
  const double x=p.x-o.x,y=p.y-o.y;
  const double C=abs(o.c*c+o.s*s),S=abs(o.c*s-o.s*c);
  double a=abs(c*x+s*y)-g.l-o.l*C-o.w*S;
  double b=abs(c*y-s*x)-g.w-o.l*S-o.w*C;
  double m=abs(o.c*x+o.s*y)-o.l-g.l*C-g.w*S;
  double n=abs(o.c*y-o.s*x)-o.w-g.l*S-g.w*C;
  if(uncertain){
    a-=std::sqrt(sq(C*o.a)+sq(S*o.b));b-=std::sqrt(sq(S*o.a)+sq(C*o.b));
    m-=o.a;n-=o.b;
  }
  return max({a,b,m,n});
}
struct Policy {double acc,tgt;};
struct Track {
  std::vector<Box> traffic[2],sets;
};
struct Value {
  double gap[2]={100,100}, penalty[2]={0,0}, worst=100, tube=0, motion=0, near=0;
  Cmd first{0,0};
};
}
extern "C" {
void single_hold(double *state,double *vehicle,double accel,double goal,double *out){
  Pose p{state[0],state[1],state[2],state[3]};
  Car g{vehicle[0],vehicle[1],vehicle[2],vehicle[3],vehicle[4]};
  Cmd u=step(p,g,accel,goal,true);
  out[0]=p.x;out[1]=p.y;out[2]=p.v;out[3]=p.h;out[4]=u.a;out[5]=u.z;
}
double support_check(double *state,double *vehicle,double *other){
  Pose p{state[0],state[1],state[2],state[3]};
  Car g{vehicle[0],vehicle[1],vehicle[2],vehicle[3],vehicle[4]};
  Box o{other[0],other[1],other[2],other[3],other[4],other[5],other[6],other[7]};
  return gap(p,std::cos(p.h),std::sin(p.h),g,o,true);
}
// flags = 1 no stress model, 2 common tail, 4 no prediction sets,
// 8 no road interval, 16 short horizon, 32 no crossing reservation,
// 64 track first action and test continuous maximum leader braking.
void branch_plan(const double *state,const double *geom,int n,const double *agents,
                 const double *forecast,int count,const double *shapes,
                 double target_y,double target_v,double follow_v,double last_a,
                 double last_z,int flags,double *out){
  const Pose init{state[0],state[1],state[2],state[3]};
  const Car g{geom[0],geom[1],geom[2],geom[3],geom[4]};
  const int horizon=(flags&16)?11:N;
  const bool route=(flags&64);
  Track ex[N];
  for(int i=0;i<n;++i){
    const double *a=agents+i*6,*f=forecast+i*15*3;
    double c=std::cos(a[3]),s=std::sin(a[3]);
    const bool lead=c>.75 && a[0]>init.x+g.l+a[4];
    const bool cross=abs(s)>.55 && s*(target_y-a[1])>0.;
    const double arrival=cross?abs(target_y-a[1])/max(.5,abs(a[2]*s)):1e6;
    for(int k=0;k<horizon;++k){
      const double t=dt*(k+1);
      int j=min(k,14);
      double eta=max(0.,t-1.5);
      const double *b=f+3*j;
      double x=b[0],y=b[1];
      if(eta>0.){
        x+=eta*(f[42]-f[33])/.3;
        y+=eta*(f[43]-f[34])/.3;
      }
      Box nominal{x,y,std::cos(b[2]),std::sin(b[2]),a[4],a[5],0,0};
      ex[k].traffic[0].push_back(nominal);
      Box hazard=nominal;
      if(cross){
        // Occupy the lane crossing for an additional 1.2 s before clearing.
        double z=t-clamp(t-arrival,0.,1.2);
        hazard={a[0]+a[2]*c*z,a[1]+a[2]*s*z,c,s,a[4],a[5],0,0};
      }else if(lead){
        // Earlier version coasts after 2 s. Route keeps braking to rest.
        const double decel=route?6.:5.;
        const double speed=max(0.,a[2]),z=min({t,route?t:2.,speed/decel});
        const double dist=speed*z-.5*decel*z*z+(speed-decel*z)*(t-z);
        hazard={a[0]+c*dist,a[1]+s*min(dist,.8*speed),c,s,a[4],a[5],0,0};
      }
      ex[k].traffic[1].push_back(hazard);
      // An approaching transverse vehicle reserves a longitudinal interval
      // at the projected route crossing. Early entry and slow clearing both
      // matter. Keep this interval independent of our chosen passing side.
      if (!(flags&32) && cross && abs(s)>.72 && a[2]>1. &&
          abs(target_y-a[1])<55. && t>=arrival-1.65 && t<=arrival+1.1){
        double xgate=a[0]+a[2]*c*min(.65,arrival);
        ex[k].traffic[1].push_back({xgate,(g.lo+g.hi)*.5,1.,0.,a[5]+1.,(g.hi-g.lo)*.5,0.,0.});
      }
    }
  }
  if(!(flags&4))for(int j=0;j<count;++j){
    const double *v=shapes+9*j;
    int k=int(v[0])-1;
    if(k>=0 && k<horizon)ex[k].sets.push_back(
      {v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8]});
  }
  // A prefix is re-optimized at every tick. Tail choices are executed only in
  // hypothetical rollouts. The planner never receives a traffic branch label.
  
  const double ref=route?min(target_v,follow_v+2.):follow_v;
  const double acc=clamp(.85*(ref-init.v),-6.,3.5);
  const double delta=route?.65:1.;
  const double slew=clamp(acc,last_a-delta,last_a+delta);
  Pose ideal=init;
  const Cmd guide=step(ideal,g,slew,target_y,!(flags&8));
  std::vector<Policy> prefixes,tails;
  for(double goal:{target_y,init.y,target_y-1.8,target_y+1.8}){
    for(double a:{slew,acc,-6.,-3.,0.,2.5})prefixes.push_back({a,goal});
    for(double a:{acc,-6.,0.,2.5})tails.push_back({a,goal});
  }
  const int branches=(flags&1)?1:2;
  auto rollout=[&](Pose &p,Value &r,int begin,int end,const Policy &u){
    for(int k=begin;k<end;++k){
      const auto cmd=step(p,g,u.acc,u.tgt,!(flags&8));
      if(!k)r.first=cmd;
      const double c=std::cos(p.h),s=std::sin(p.h);
      for(int l=0;l<branches;++l){
        double z=100;
        for(const auto &o:ex[k].traffic[l]){
          if(abs(o.x-p.x)>o.l+o.w+g.l+g.w+4. || abs(o.y-p.y)>o.l+o.w+g.l+g.w+4.)continue;
          z=min(z,gap(p,c,s,g,o,false));
        }
        r.gap[l]=min(r.gap[l],z);
        r.penalty[l]+=sq(max(0.,1.8-z));
      }
      if(!ex[k].sets.empty()){
        double worst=100.;
        for(const auto &o:ex[k].sets)
          worst=min(worst,gap(p,c,s,g,o,true));
        r.worst=min(r.worst,worst);
        r.tube+=sq(min(3.,max(0.,.35-worst)));
      }
      r.motion+=.32*sq(p.y-target_y)+.068*sq(p.v-target_v)+
                  .065*sq(cmd.a)+.07*sq(p.v*cmd.z)+3.*sq(p.h);
    }
  };
  auto value=[&](const Value &r,int l){
    // Track the actually available first input of a lane-following feedback
    // policy. This avoids always deferring the planned lane return to a tail.
    const double tracking=route?(.7*sq(r.first.a-guide.a)+.55*sq(max(2.,init.v)*(r.first.z-guide.z))
                                 +.14*sq(r.first.a-last_a)):0.;
    return Score{min(.5,r.gap[l]),-tracking-r.motion/horizon-2.0*r.penalty[l]/horizon
                 -.36*r.tube-.08*sq(r.first.a-slew)-.042*sq(r.first.a-last_a)
                 -.03*sq(init.v*(r.first.z-last_z)),int(r.worst>=.35)};
  };
  Score best{-1e12,-1e12};
  double min_tube=-1e6,first_gap=0;
  int good=0,good_full=0,split=0,chosen=0,n_eval=0;
  Cmd action{};
  for(const auto &u:prefixes){
    Pose p=init; Value r;
    rollout(p,r,0,D,u);
    const double pg=min(r.gap[0],r.gap[1]);
    Score scores[2]={{-1e12,-1e12},{-1e12,-1e12}};
    double tubes[2]={100,100};
    int ix[2]={-1,-1};
    bool possible[2]={false,false};
    for(int j=0;j<int(tails.size());++j){
      auto q=p;auto w=r;rollout(q,w,D,horizon,tails[j]);++n_eval;
      Score both=value(w,0);
      if(flags&2){
        auto stress=value(w,1);
        both={min(both.feasible,stress.feasible),.7*both.quality+.3*stress.quality,both.full};
      }
      for(int l=0;l<branches;++l){
        auto res=(flags&2)?both:value(w,l);
        if(res.feasible>=.5 && w.worst>=.35)possible[l]=true;
        if(scores[l]<res){
          scores[l]=res;ix[l]=j;tubes[l]=w.worst;
        }
      }
    }
    Score robust=scores[0];
    if(branches==2)robust={min(robust.feasible,scores[1].feasible),
                            .7*scores[0].quality+.3*scores[1].quality,min(scores[0].full,scores[1].full)};
    if(robust.feasible>=.5)++good;
    if(possible[0] && (branches==1 || possible[1]))++good_full;
    if(best<robust){
      best=robust;action=r.first;min_tube=min(tubes[0],tubes[1]);
      split=branches==2&&ix[0]!=ix[1];first_gap=pg;chosen=int(&u-prefixes.data());
    }
  }
  out[0]=action.a;out[1]=action.z;out[2]=best.feasible;out[3]=best.quality;
  out[4]=good;out[5]=min_tube;out[6]=good_full;out[7]=split;
  out[8]=first_gap;out[9]=chosen;out[10]=n_eval;out[11]=reserve_gap(init,g);
}
}
