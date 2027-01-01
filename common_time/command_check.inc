// Work only on candidates at the highest admissible first priority.
// The incumbent anchor has precedence on exact ties, just as in allocate4.
const double target=min(.15,best.urgent);
auto eligible=[&](const Verdict& z) {
    return min(.15,z.urgent)==target && z.g>=min(.0001,anchor.g)
        && z.progress>=anchor.progress-.35;
};
auto same=[](const Verdict& x,const Verdict& y) {
    return x.cmd.a==y.cmd.a && x.cmd.z==y.cmd.z;
};
const Verdict *lo=nullptr,*hi=nullptr,*midpoint=nullptr;
auto visit=[&](const Verdict& z) {
    if(!eligible(z))return;
    if(!lo || z.cost+z.lower<lo->cost+lo->lower)lo=&z;
    if(!hi || z.cost+z.upper<hi->cost+hi->upper)hi=&z;
    if(!midpoint || z.cost+z.risk<midpoint->cost+midpoint->risk)midpoint=&z;
};
visit(anchor);
for(int i=0;i<used;++i)visit(pool[i]);
const double upper=hi->cost+hi->upper;
bool group_ok=true, candidate_ok=true, rival=false, different=false;
int n_valid=0;
for(int i=0;i<used;++i){
    const Verdict &z=pool[i];
    if(!eligible(z))continue;
    ++n_valid;
    if(z.lower>z.risk+1.e-8 || z.risk>z.upper+1.e-8)++log_counts[9];
    if(z.upper-z.lower>1.e-8)different=true;
    const bool possible=z.cost+z.lower<=upper+1.e-8;
    if(z.index!=hi->index && possible)candidate_ok=false;
    if(!same(z,*hi)){
        rival=true;
        if(possible)group_ok=false;
    }
}
++log_counts[0];
log_counts[1]+=rival;
log_counts[2]+=group_ok;
log_counts[3]+=candidate_ok;
log_counts[4]+=rival && group_ok;
log_counts[5]+=!same(*lo,best);
log_counts[6]+=!same(*hi,best);
log_counts[7]+=lo->index!=best.index;
log_counts[8]+=hi->index!=best.index;
log_counts[9]+=(midpoint->index!=best.index || !n_valid ||
          (group_ok && (!same(*lo,best) || !same(*hi,best))) ||
          (candidate_ok && (lo->index!=best.index || hi->index!=best.index)));
log_counts[10]+=rival && candidate_ok;
log_counts[11]+=different;
log_counts[12]+=rival && different;
log_counts[13]+=rival && different && group_ok;
log_counts[14]+=rival && different && candidate_ok;
