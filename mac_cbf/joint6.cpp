// Supplemental finite-horizon controls for exchanging longitudinal order.
// Reuse the same yaw projection, RK4 and oriented support primitives.
#include "branch_rollout.cpp"

namespace {
constexpr int H6=35;
struct Y6 { Box b; double vx,vy; };
struct Choice {
    double price=1.e100,minsep=100.,focus=100.,other=100.,early=100.,first=100.,peak=0.,dv=0.;
    double tail=0.,dx=0.,aim=0.,exposure=0.,road=100.,lateral=0.,smooth=0.,travel=0.;
    Cmd u{};int index=-1;
};
double steer6(Pose p,double dest,double strength){
    const double err=dest-p.y;
    // s-curve approach to the braking parabola of the lateral double integrator.
    const double vy=p.v*std::sin(p.h);
    const double want=std::copysign(min({3.72,3.7*abs(err),std::sqrt(1.24*strength*abs(err))}),err);
    const double ay=clamp(7.0*(want-vy),-strength,strength);
    return p.y+max(5.,p.v)*std::tan(clamp(p.h+ay/(2.8*max(1.,p.v)),-.38,.38))/.95;
}
double pace6(double v,double a,double vmax,double slew){
    // Discrete ramp to zero acceleration. Limit each step to remaining speed.
    const double r=max(0.,vmax-v);
    double want=min(3.5,.5*(std::sqrt(sq(slew)+80.*r*slew)-slew));
    return min(10.*r,clamp(want,a-slew,a+slew));
}
}
extern "C" void refine6(double* state,double* geom,int n,double* tracks,double* args,double *out,double *trace){
    const Pose init{state[0],state[1],state[2],state[3]};
    const Car g{geom[0],geom[1],geom[2],geom[3],geom[4]};
    const double y=args[0],cap=args[2],last_a=args[3],last_z=args[4];
    const double ref_a=args[5],ref_z=args[6],base_dx=args[7],base_min=args[8];
    const int focus=int(args[9]),mode=int(args[10]); // 1 approach, 2 exchange, 3 return, 4 fine clearance, 5 crossing
    const double side=args[11],pturn=args[12],migration=args[13],desired=args[14];
    const bool social=args[15]>0.,save=args[16]>0.;
    const double base_early=args[17];
    std::vector<std::array<Y6,H6>> pred(n);
    for(int i=0;i<n;i++){
        const double *r=tracks+9*i;
        double vx=r[2]*std::cos(r[3]),vy=r[2]*std::sin(r[3]);
        bool crossing=abs(std::sin(r[3]))>.50;
        double dist=side*(y-r[1]);
        double close=side*vy;
        double adv=max(.0,min(3.3,max(migration,1.35*close+.32)));
        for(int j=0;j<H6;++j){
            double t=(j+1)*.1,q=min(t,1.);
            double ax=clamp(r[4],-4.,1.8);
            double dx=vx*t+ax*q*(t-.5*q);
            double dy=vy*(crossing?t:min(t,1.35));
            double h=r[3];
            if(i==focus && mode==2 && dist>.0 && (pturn>.45 || close>.45)){
                // Positive migration forecast anchored to measured lateral velocity.
                // Bound the continuation to the route, no observation of driver labels.
                double s=min(t,1.5),acc=clamp(2.*(adv-1.5*close)/2.25,-1.6,1.8);
                double v1=clamp(close+acc*s,0.,2.4);
                double d=max(0.,s*(close+.5*acc*s)+max(0.,t-s)*max(.90,v1));
                if(d>dist)v1=0.;
                dy=side*min(dist,d);
                h=std::atan2(side*v1,max(vx,1.));
                dx=vx*t+clamp(ax,-3.,.8)*q*(t-.5*q);
            }
            pred[i][j]={{r[0]+dx,r[1]+dy,std::cos(h),std::sin(h),r[6],r[7],0,0},vx+ax*q,vy};
        }
    }
    Choice best,reference; int tested=0;
    auto attempt=[&](double dest,double strength,int delay,int profile){
        Pose p=init;Choice e;e.aim=dest;e.index=tested++;
        double prev=last_a,yaw=last_z;
        double risk=0.,tail=0.,prio=0.,buffer=0.;
        std::vector<double> brake(n,0.);
        for(int j=0;j<H6;++j){
            double a=pace6(p.v,prev,cap,profile==1?.76:.45);
            if(args[19]>0. && mode==1 && j==0)a=min(3.5,10.*max(0.,cap-p.v));
            if(profile==2)a=min(3.5,10.*max(0.,cap-p.v));
            if(profile==3)a=min(10.*max(0.,cap-p.v),max(a,ref_a));
            if(profile==4)a=clamp(ref_a,prev-.40,prev+.40);
            if(profile==5)a=ref_a;
            if((profile==4 || profile==5)&&j>=5)a=pace6(p.v,prev,cap,.45);
            if(profile<0)a=j==0?ref_a:pace6(p.v,prev,cap,.6);
            double aim=j<delay?y:dest;
            if(strength>0.)aim=steer6(p,aim,strength);
            if(profile<0 && j==0)aim=p.y+max(5.,p.v)*std::tan(p.h+ref_z/2.8)/.95;
            const double old_y=p.y;
            Cmd u=step(p,g,min(a,10.*max(0.,cap-p.v)),aim,true);
            if(j==0)e.u=u;
            double w=1.-.5*j/H6;
            e.road=min(e.road,reserve_gap(p,g));
            e.smooth+=w*(sq(u.a-prev)+.26*sq(p.v*(u.z-yaw)));
            e.lateral+=sq(p.y-y);e.travel+=abs(p.y-old_y);
            prev=u.a;yaw=u.z;
            double c=std::cos(p.h),s=std::sin(p.h);
            for(int i=0;i<n;i++){
                const auto &o=pred[i][j];
                const Box &b=o.b;
                const double dx=p.x-b.x,dy=p.y-b.y;
                const double r=gap(p,c,s,g,b,false);
                e.minsep=min(e.minsep,r);
                if(j<8)e.early=min(e.early,r);
                if(j==0)e.first=min(e.first,r);
                if(i==focus)e.focus=min(e.focus,r);else e.other=min(e.other,r);
                const double approach=max(0.,o.vx-p.v*c);
                const double lateral=abs(dy)-g.w-b.w-g.l*abs(s)-b.l*abs(b.s);
                const double free=dx-g.l-b.l;
                if(b.c>.85 && dx>0. && free<35. && approach>.05){
                    // Counterfactual response to THIS path: deceleration to
                    // match ego after .45 s latency. Bound and slew the proxy.
                    double demand=sq(approach)/(2.*max(.45,free-1.5-.45*approach));
                    double active=clamp((.42-lateral)/.65,0.,1.);
                    double need=active*min(5.,demand);
                    brake[i]=clamp(need,max(0.,brake[i]-.5),brake[i]+.5);
                    e.peak=max(e.peak,brake[i]);e.dv+=.1*brake[i];
                    e.exposure+=.1*active*max(0.,2.5-free);
                    if(i!=focus)tail+=sq(need);
                }
                const double smoothgap=r-.05*(abs(o.vx-p.v*c)+abs(o.vy-p.v*s));
                risk+=w*(sq(max(0.,.65-smoothgap))+20.*sq(min(0.,smoothgap)));
                if(r<.1)prio+=w*(.1-r);
                if(i==focus && mode==2 && pturn<.995 && j<15){
                    const auto* raw=tracks+i*9;
                    Box alt=b;alt.y=raw[1]+min(.8,.1*(j+1))*raw[2]*std::sin(raw[3]);
                    buffer+=(1.-pturn)*sq(max(0.,.30-gap(p,c,s,g,alt,false)));
                }
            }
            if(save){
                double *f=trace+((e.index*H6+j)*8);
                double row[]={p.x,p.y,p.v,p.h,u.a,u.z,e.minsep,e.dv};std::copy_n(row,8,f);
            }
        }
        e.dx=p.x-init.x;
        e.tail=tail;
        if(e.index==0){reference=e;return;}
        // No wider escape purchased with a large projected braking
        // increase on a third party outside the exchanging pair.
        if(social && e.tail>reference.tail+1.)return;
        if(e.road<-.00001 || e.other<min(.35,reference.other)-1.e-7 ||
            e.first<min(.20,reference.first)-1.e-7 || (mode!=2 && e.early<min(.1,reference.early)-1.e-7))return;
        if(social && (mode==4 || mode==5 || mode==3) &&
           (e.dv>reference.dv+.15 || e.peak>reference.peak+.30))return;
        if(mode==4 || mode==5){
            if(e.minsep<min(.95,max(.45,base_min)) || e.early<min(.4,base_early) ||
                e.dx<base_dx-.15)return;
        }else{
            if(e.dx<base_dx-.58 || e.other<.15)return;
            if(mode==3 && (e.minsep<.52 || e.peak>.85))return;
            if(mode==1 && e.minsep<.15)return;
        }
        e.price=400.*risk+6000.*prio+60.*buffer+2.8*e.smooth+1.2*e.travel+.052*e.lateral
                 -14.*e.dx+1.5*sq(e.u.a-last_a)+.65*sq(init.v*(e.u.z-last_z));
        if(social)e.price+=95.*e.dv+55.*sq(e.peak)+90.*e.exposure+20.*tail;
        if(mode==2)e.price+=15.*sq(dest-desired)+8.*sq(p.y-desired)+14.*sq(max(0.,abs(p.y-y)-3.65));
        if(mode==1)e.price+=115.*sq(dest-desired);
        if(mode==3)e.price+=22.*sq(p.y-y);
        if(mode==4)e.price+=18.*sq(p.y-y);
        if(e.price<best.price)best=e;
    };
    attempt(args[18],0.,0,-1);
    if(mode==2){
        for(double b:{2.70,3.05,3.40,3.75,4.45}){
            if(b>4.4 && pturn<.54)b=6.35;
            double dest=clamp(y-side*b,g.lo+g.w+.09,g.hi-g.w-.09);
            for(double ay:{2.15,3.35,4.48})
                for(int pr:{0,1,2})attempt(dest,ay,0,pr);
        }
    }else if(mode==1 || mode==3){
        for(double dest:{y,desired,init.y})
            for(double ay:{0.,1.8,3.0})for(int pr:{0,1,2})attempt(dest,ay,0,pr);
    }else if(mode==4){
        for(double v:{-.85,-.42,0.,.42,.85})
            for(int pr:{0,4,5})attempt(clamp(y+v,g.lo+g.w+.025,g.hi-g.w-.025),0.,0,pr);
    }else if(mode==5){
        for(double v:{y,args[18],init.y})for(int pr:{0,4})attempt(v,0.,0,pr);
    }
    if(best.index>0){
        if(mode==4 && best.minsep<reference.minsep+.025)best.index=-1;
        if(mode==5 && (best.minsep<min(.84,reference.minsep) || best.minsep<.60 ||
            best.u.a>ref_a+.90 || best.u.a<ref_a-.85))best.index=-1;
    }
    bool use=best.index>0;
    if(!use)best=reference;
    double ans[]={best.u.a,best.u.z,double(tested),double(best.index),best.minsep,best.early,best.first,
        best.dx,best.aim,best.dv,best.peak,best.road,best.other,best.focus,reference.dv,reference.peak,reference.minsep};
    std::copy_n(ans,17,out);
}
