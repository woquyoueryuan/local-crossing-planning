"""Evaluate three cost rankings on identical candidate sets. Only common time acts."""
import argparse
import ctypes as ct
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as routine
from run import ROOT, OUT, SC, SH, patch, rev, torch, pd
from mac_cbf.urban import UrbanTraffic, PassiveUrbanTraffic
from mac_cbf.transfer import PerturbedTraffic

NAMES=['ticks','multiple','cert_cmd','cert_candidate','multiple_cert_cmd',
       'different_static','different_dynamic','index_static','index_dynamic',
       'violations','multiple_cert_candidate','width','multiple_width',
       'width_cert_cmd','width_cert_candidate']
ENV={'reactive':UrbanTraffic,'passive':PassiveUrbanTraffic,'layout':PerturbedTraffic,
     'noncross':rev.InteractiveTrafficEnv}


def build_shadow(transform=None):
    src=(ROOT/'mac_cbf/slot4.cpp').read_text()
    src='#include "common_time.h"\n'+'''
static thread_local std::uint64_t log_counts[15] = {};
extern "C" void read_log(std::uint64_t *out) {
    for(int i=0;i<15;++i){out[i]=log_counts[i];log_counts[i]=0;}
}
'''+src
    src=patch(src,'double risk=0.,reserve=100.;','double risk=0.,reserve=100.,lower=0.,upper=0.;')
    src=patch(src,'double side=0.,press=0.,','double old_margin=100.,static_gap=100.; double side=0.,press=0.,')
    src=patch(src,'margin=min(margin,safe);','''
               const double offsets[]={c*dx+s*dy,c*dy-s*dx,b.c*dx+b.s*dy,b.c*dy-b.s*dx};
               const double supports[]={g.l+b.l*C+b.w*S,g.w+b.l*S+b.w*C,
                                        b.l+g.l*C+g.w*S,b.w+g.l*S+g.w*C};
               const double disp[]={c*rx+s*ry,c*ry-s*rx,b.c*rx+b.s*ry,b.c*ry-b.s*rx};
               const double exact=common_minimum(offsets,supports,disp,safe);
               ++observed[0];
               observed[1]+=exact-safe>1.e-8;
               observed[2]+=(safe<=0. && exact>1.e-8);
               observed[5]+=(safe<=0. && dg>1.e-8);
               static_gap=min(static_gap,dg);
               old_margin=min(old_margin,safe);
               margin=min(margin,exact);''')
    src=patch(src,'z.risk+=weight*125.*sq(max(0.,.90-margin))+.75*sq(max(0.,p.v-vstar));','''
            if(old_margin<100.) {
                ++observed[3];
                observed[4]+=min(1.20,margin)-min(1.20,old_margin)>1.e-8;
            }
            z.lower+=weight*125.*sq(max(0.,1.20-static_gap))+.75*sq(max(0.,p.v-vstar));
            z.upper+=weight*125.*sq(max(0.,1.20-old_margin))+.75*sq(max(0.,p.v-vstar));
            z.risk+=weight*125.*sq(max(0.,1.20-margin))+.75*sq(max(0.,p.v-vstar));''')
    line='out[0]=best.cmd.a;out[1]=best.cmd.z;'
    src=patch(src,line,(HERE/'command_check.inc').read_text()+'\n'+line)
    if transform is not None: src=transform(src)
    lib=OUT/('command_audit.so' if transform is None else 'export_costs.so')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared','-I',str(ROOT/'mac_cbf'),
                    '-I',str(HERE),'-x','c++','-','-o',str(lib)],input=src.encode(),check=True)
    return lib


def init(lib):
    global handle
    rev._init_worker(str(lib))
    handle=ct.CDLL(str(lib))
    for getter in [handle.read_log,handle.read_counts]:
        getter.argtypes=[ct.POINTER(ct.c_uint64)]
        getter.restype=None


def trial(job):
    panel,seed,scene,shift=job
    d=rev.run_episode(rev._G_NET,rev._G_REFS,'Envelope',scene,shift,seed,None,None,ENV[panel],rev._G_SO)
    log=(ct.c_uint64*len(NAMES))()
    handle.read_log(log)
    counter=(ct.c_uint64*6)()
    handle.read_counts(counter)
    assert d['steps']==log[0] and log[9]==0
    assert log[3]<=log[2] and log[10]<=log[4] and log[14]<=log[13]
    return dict(panel=panel,seed=seed,scenario=scene,shift=shift,**dict(zip(NAMES,log)),
                **dict(zip(routine.COUNTS,counter)),
                **{k:d[k] for k in ['goal','collided','near','min_clearance','jerk','delivered']})


def schedule():
    for group in ['reactive','passive']:
        yield from product([group], range(95000,95024),['intersection_cross'],['nominal','shift_sensor'])
    yield from product(['layout'],range(94000,94016),['intersection_cross'],SH)
    yield from product(['noncross'],range(395800,395824),SC,SH)


def report(df):
    jobs=list(df[['panel','seed','scenario','shift']].itertuples(index=False,name=None))
    assert jobs==list(schedule()) and len(jobs)==360 and df.violations.sum()==0
    fields=NAMES+list(routine.COUNTS)
    totals=df.groupby('panel')[fields].sum()
    totals.loc['all']=totals.sum()
    print(totals.to_string())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    routine.run_synthetic.verify()
    if args.rerun:
        OUT.mkdir(exist_ok=True,parents=True)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with ProcessPoolExecutor(args.workers,mp_context=get_context('fork'),
                                 initializer=init,initargs=(build_shadow(),)) as pool:
            data=[]
            for r in pool.map(trial,schedule(),chunksize=2):
                data.append(r)
                if len(data)%24==0:
                    print(len(data),'of 360',flush=True)
                    pd.DataFrame(data).to_csv(OUT/'commands.csv',index=False)
        report(pd.DataFrame(data))
    else:
        report(pd.read_csv(HERE/'commands.csv'))
