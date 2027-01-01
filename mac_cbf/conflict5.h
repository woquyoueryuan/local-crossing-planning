// Estimate time until even the longitudinally fastest admissible ego is caught.
// Only a longitudinal reach bound, not a collision time or a probability.
// Interpret a straight continuation and migration into the route as alternatives.
struct Conflict {
  double plane=1.e5,clock=100.,exit=0.,inward=0.,span=0.;
  int observer=-1;
  bool prepare=false,side=false,deadline=false;
};
Conflict estimate(const Pose&p,const Car&g,int n,const double* others,double target,double cruise,
                  bool guard,bool order,double held,double memory,const double *approach,bool speculative){
  Conflict u;
  const double rate=max(0.,(30.-p.v)/3.5);
  for(int i=0;i<n;++i){
    const double *o=others+9*i;
    double dx=o[0]-p.x, y=o[1]-target, c=std::cos(o[3]),s=std::sin(o[3]);
    double vx=o[2]*c,vy=o[2]*s;
    if(order && abs(s)>.55 && o[6]>.7 && abs(vy)>1.5){
      const double tt=-y/vy,range=dx+vx*clamp(tt,0.,5.);
      const double eta=range/max(2.,cruise);
      if(tt>-.9 && tt<5.8 && range>-g.l-o[6] && eta<4.8 && abs(tt-eta)<1.85){
         u.deadline=true;
         u.plane=min(u.plane,o[0]+vx*max(0.,tt)+g.l+o[7]);
      }
    }
    if(!guard || c<.93 || dx>=-g.l-o[6] || vx<30.35 || abs(y)>5.0)continue;
    double gap=-dx-g.l-o[6];
    // Catch time against speed-limited maximum progress, no lateral sacrifice.
    double loss=1.75*rate*rate;
    double t=(gap-loss)/(vx-30.);
    if(t<rate){
      double dv=vx-p.v;
      t=2.*gap/(dv+std::sqrt(max(0.,dv*dv-7.*gap)));
    }
    if(t>.0 && t<6. && t<u.clock){
      u.clock=t;u.observer=i;
    }
  }
  if(memory>0. && guard){
    u.side=true;u.exit=held;
  }else if(u.observer>=0){
    auto o=others+9*u.observer;
    double dy=o[1]-target;
    double sign=dy>0.?1.:-1.;
    if(abs(dy)<1.)sign=target>(g.lo+g.hi)*.5?-1.:1.;
    double end=sign>0.?g.hi-g.w-.25:g.lo+g.w+.25;
    // The far connected component of road minus the union of both possible
    // follower bands. Require enough time to translate before the deadline.
    const double reach=max(0.,u.clock-.15);
    const double d=sign*(o[1]-p.y)+g.w+o[7]+.3;
    u.inward=-sign*o[2]*std::sin(o[3]);
    u.span=d;
    u.prepare=abs(dy)<4.65;
    // A shrinking side interval or a simultaneous second closing lane
    // distinguishes an intrusion from an ordinary through pass.
    bool occupied=false;
    for(int j=0;j<n;++j){
      auto b=others+9*j;
      if(j==u.observer || b[0]>=p.x || b[0]<p.x-35.)continue;
      if(b[2]*std::cos(b[3])>30.35 && abs(b[1]-target)<g.w+b[7])occupied=true;
    }
    const bool migration=-sign*approach[u.observer]>.23 && u.inward>.12;
    if((speculative || migration || occupied || abs(dy)<g.w+o[7]) &&
       u.prepare && sign*(end-o[1])>g.w+o[7]+.22 &&
       d>.4 && 2.1*reach*reach+sign*p.v*std::sin(p.h)*reach>d &&
       sign*(end-target)>2.2){
        u.exit=clamp(o[1]+sign*(g.w+o[7]+1.20),g.lo+g.w+.25,g.hi-g.w-.25);
        // Intersect with the near face of any slower leading vehicle
        // reachable over the lookahead. A narrower intermediate refuge may
        // be the only common solution. Every trajectory is re-screened.
        for(int j=0;j<n;++j){
            const auto b=others+9*j;
            if(b[0]<p.x || std::cos(b[3])<.90 || sign*(b[1]-o[1])<=g.w+b[7])continue;
            if(b[0]-p.x-g.l-b[6]>3.5*max(0.,30.-b[2]*std::cos(b[3]))+1.)continue;
            const double wall=b[1]-sign*(g.w+b[7]+.68);
            if(sign*(wall-u.exit)<0.)u.exit=wall;
        }
        u.side=sign*(u.exit-p.y)>1. && sign*(u.exit-o[1])>g.w+o[7]-.6;
    }
  }
  return u;
}
// A bounded double-integrator switching curve expressed as a virtual
// lane target. step() remains the sole actuator and road projection.
double steer_target(const Pose&p,double aim){
   double dy=aim-p.y;
   double vy=p.v*std::sin(p.h);
   const double v=std::copysign(min(5.15,std::sqrt(2.*3.45*abs(dy))),dy);
   const double ay=clamp(6.8*(v-vy),-4.5,4.5);
   const double h=clamp(p.h+ay/(2.8*max(1.,p.v)),-.38,.38);
   return p.y+max(5.,p.v)*std::tan(h)/.95;
}
