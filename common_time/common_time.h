// Frozen rectangles, signed offsets p, summed supports h, translation q.
// The dual has either one active line or two with opposite slopes.
#pragma once
#include <cmath>
#include <algorithm>
#include <cstdint>
static thread_local std::uint64_t observed[6] = {};
extern "C" void read_counts(std::uint64_t *out) {
    for(int j=0;j<6;++j){out[j]=observed[j]; observed[j]=0;}
}
inline double common_minimum(const double *p,const double *h,const double *q,
                             double old) {
    double pos[4],neg[4],speed[4];
    for (int i=0;i<4;++i) {
        const double u=q[i]>=0. ? p[i] : -p[i];
        pos[i]= u-h[i]; neg[i]=-u-h[i]; speed[i]=std::abs(q[i]);
    }
    double best=old;
    for(int i=0;i<4;++i) if(speed[i]>0.) {
        for(int j=0;j<4;++j) if(speed[j]>0.) {
            // Convex combinations cannot exceed both intercepts.
            if(pos[i]<=best && neg[j]<=best) continue;
            const double both=(speed[j]*pos[i]+speed[i]*neg[j])/(speed[i]+speed[j]);
            best=std::max(best,both);
        }
    }
    return best;
}
extern "C" double interval_test(const double *p,const double *h,const double *q) {
    double old=-1.e100;
    for (int j=0;j<4;++j)
        old=std::max(old,std::abs(p[j])-h[j]-std::abs(q[j]));
    return common_minimum(p,h,q,old);
}
