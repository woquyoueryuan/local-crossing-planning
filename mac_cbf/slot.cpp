// Reuse the exact road projection and rigid-body support primitives.
#include "branch_rollout.cpp"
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
};
}
extern "C" void allocate(double* state,double* geom,int n,double* others,int count,double* sets,
                 double ystar,double vstar,double last_a,double last_z,double last_y,int flags,double* out){
    Pose init{state[0],state[1],state[2],state[3]};
    Car g{geom[0],geom[1],geom[2],geom[3],geom[4]};
    const bool protect=!(flags&1),slots=!(flags&2),escape=!(flags&4);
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
            }else if(protect && dx< -g.l-l){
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
            double pad=slots&&cross?min(.44,.11+.105*t):0.;
            model[k].cars.push_back({{x,y,c,s,l,w,0.,0.},v*c,v*s,v*pad,cross});
        }
    }
    for(int j=0;j<count;++j){
        auto a=sets+10*j;
        model[int(a[0])-1].sets.push_back({{a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8]},a[9]});
    }
    const double acc=clamp(.95*(min(vstar,max(ref,lower))-init.v),-6.,3.5);
    const double guide=clamp(acc,last_a-.5,last_a+.5);
    double goals[]={ystar,init.y,ystar-.7,ystar+.7,ystar-1.8,ystar+1.8,ystar-3.55,ystar+3.55};
    const double inputs[]={guide,acc,-6.,-3.,-1.5,0.,1.5,3.5};
    const double suffix[]={-6.,-2.,0.,1.5,3.5,acc};
    Verdict best;best.cost=1.e20;
    int feasible=0,buffered=0,ix=0;
    // Preserve enumeration multiplicities and tie order for repeated
    // targets (e.g. narrow roads or the fixed-target ablation).
    double unique[8]; int good[8],buffer[8],nu=0;
    for(double aim:goals){
      if(!escape)aim=ystar;
      const double span=max(0.,.5*(g.hi-g.lo)-g.w-.2), mid_y=.5*(g.lo+g.hi);
      aim=clamp(aim,mid_y-span,mid_y+span);
      int j=0;
      for(;j<nu && unique[j]!=aim;++j){}
      if(j<nu){ix+=48;feasible+=good[j];buffered+=buffer[j];continue;}
      int g0=feasible,b0=buffered;
      unique[nu]=aim;
      for(double first:inputs){
        Pose mid{};
        Verdict common;
        for(int m=0;m<6;m++){
        double late=suffix[m];
        Verdict z;Pose p=init;z.goal=aim;z.index=ix++;
        if(m>0){z=common;z.index=ix-1;p=mid;}
        for(int k=m>0?8:0;k<L;++k){
          double a0=k<8?first:late;
          const double a=min(a0,max(0.,(vstar-p.v)*10.));
          const Cmd u=step(p,g,a,aim,true);
          if(k==0)z.cmd=u;
          double c=std::cos(p.h),s=std::sin(p.h),vx=p.v*c;
          double ey=g.l*abs(s)+g.w*c,ex=g.l*c+g.w*abs(s);
          double weight=1.-.62*(k+1)/L;
          double side=0.,press=0.,threat=0.;
          for(const auto &o:model[k].cars){
             const Box &b=o.b;
             const double dx=b.x-p.x,dy=b.y-p.y;
             // Clip diagnostic minima at ranges irrelevant for selection.
             if(abs(dy)>ey+b.l+b.w+o.pad+4.)continue;
             double lat=abs(dy)-ey-abs(b.s)*b.l-abs(b.c)*b.w;
             double xgap=abs(dx)-ex-abs(b.c)*b.l-abs(b.s)*b.w;
             const double dg=gap(p,c,s,g,b,false);
             z.g=min(z.g,dg);
             if(k<8)z.urgent=min(z.urgent,dg);
             if(k==0)z.limited=min(z.limited,dg);
             double deficit=max(0.,.55-dg);
             threat=max(threat,600.*sq(deficit)+1800.*(dg<=.0001));
             side=max(side,3.*sq(max(0.,1.75-dg)));
             if(o.crossing && slots){
                // A candidate may precede or follow the crossing. The past
                // and future positions in its time band form a swept box.
                Box swept=b;
                swept.l+=o.pad;
                double band=gap(p,c,s,g,swept,false);
                z.time=min(z.time,band);
                threat=max(threat,240.*sq(max(0.,.36-band)));
             }else if(b.c>.75 && lat<.55){
                const double closing=dx>=0?vx-o.vx:o.vx-vx;
                double need=1.45+max(0.,closing)*1.1+sq(max(0.,closing))/10.+(dx>=0?.13*vx:0.);
                double free=xgap-need;
                if(dx>=0.)z.front=min(z.front,free);else z.rear=min(z.rear,free);
                if(dx>=0.||protect)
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
          if(k==7){common=z;mid=p;}
        }
        z.progress=p.x-init.x;
        z.cost+= 3.*sq(p.y-ystar)+1.4*sq(p.v*std::sin(p.h)) - 5.*z.progress
            + 2.2*sq(z.cmd.a-last_a)+.8*sq(z.cmd.a-guide)+2.*sq(init.v*(z.cmd.z-last_z))
            + 1.35*sq(aim-last_y);
        if(z.g>=.35)feasible++;
        if(z.g>=.35 && z.time>=.2)buffered++;
        double s=min(.15,z.urgent),b=min(.15,best.urgent);
        if(ix==1 || s>b || (s==b && z.cost<best.cost))best=z;
        }
      }
      good[nu]=feasible-g0;buffer[nu]=buffered-b0;++nu;
    }
    out[0]=best.cmd.a;out[1]=best.cmd.z;out[2]=best.urgent;out[3]=feasible;out[4]=buffered;
    out[5]=min(.35,best.tube);out[6]=0.;out[7]=reserve_gap(init,g);out[8]=best.index;
    out[9]=-best.cost;out[10]=best.limited;out[11]=ix;out[12]=guide;out[13]=best.front;
    out[14]=best.rear;out[15]=best.time;out[16]=best.goal;out[17]=best.g;
    out[18]=best.progress;out[19]=best.padding;out[20]=abs(last_y-best.goal)>.01;out[21]=turns;
}
