"""Development only. Evaluate persistent-identity routing families on WMT24 and WMT25."""
from collections import defaultdict
from pathlib import Path
import os,json
import numpy as np
from rank2.mt_lock import verify
from rank2.mt_verify import check
from rank2.mt_data import samples,metadata,ROOT,sha,SEL
from rank2.mt_select import adjust
from rank2.mt_inference import Resampling,DRAWS,SEED
from rank2.route import predict
from rank2.route_eval import analyze,groups
from rank2.decision import save

def panel(A,d,variant,rng,choices,report):
    a,u,w=adjust(A,variant,'select')
    b,r,v=adjust(d,variant,'assess')
    assert choices['fingerprint']==a.fingerprint() and report['fingerprint']==b.fingerprint()
    assert a.models==b.models and a.systems==b.systems and a.unit=='esa'
    arms={k:choices['choices'][k]['choice'] for k in ['Pair','Full','Eight','RRP','Two']}
    out=predict(a.scores,a.grade(u)/100,b.scores,w,arms,trees=variant in ('main','organizers'))
    summary,draws=analyze(out,b.scores,b.grade(r),rng.view(b,v),b.models)
    assert summary['anchor']==choices['system_choice']
    for name,control in list(zip(arms,arms))+[('Fixed','FixedSystem'),('Uniform','Uniform')]:
        idx=summary['names'].index(name)
        assert abs(summary['mean'][idx][0]-report['scores'][control]['value'])<1.e-9
    gap=-report['scores']['FieldOracle']['value']+report['scores']['FixedSystem']['value']
    assert abs(summary['empirical_gap']-gap)<1.e-9
    summary.update(key=b.key,documents=len(np.unique(b.groups)),n=len(v),lp=b.lp,year=b.year,
        variant=variant,training=len(w),systems=b.systems,models=b.models)
    return summary,draws

def main(*args):
    base=verify();result=check()['analyses']
    m=metadata()
    panels={d.key:d for d in samples('assess',meta=m)}
    rng=Resampling(panels)
    root=Path(os.environ['RANK_PRIVATE'])
    for variant in args:
        scheme='organizers' if variant=='organizers' else 'main'
        A={d.key:d for d in samples('select',scheme,m)}
        B=panels if scheme=='main' else {d.key:d for d in samples('assess',scheme,m)}
        ids=base['panels'] if variant=='main' else base['variants'][variant]
        r={};sim={}
        for k,v in ids.items():
            if v['unit']!='esa':continue
            r[k],sim[k]=panel(A[k],B[k],variant,rng,v,result[variant]['panels'][k])
            print('done',variant,k,len(r[k]['names']),flush=True)
        assert len(r)==(23 if variant in ['main','segment','noblank','nospeech'] else 14)
        out={}
        for year in ('both','wmt24','wmt25','omit_egypt'):
            keys=[k for k in r if (year=='both' or year==r[k]['year'] or (year=='omit_egypt' and 'en-ar_EG' not in k))]
            if keys:out[year]=groups([sim[k] for k in keys])
        save(root/('route_'+variant+'.json'),dict(job=os.environ['SLURM_JOB_ID'],seed=SEED,draws=DRAWS,lock=sha(SEL),
            variant=variant,panels=r,summary=out,code={k:sha(ROOT/'rank2'/k)
                for k in ['route.py','route_eval.py','route_dev.py','mt_inference.py']}))
        print('PASS',variant,len(r),out['both']['gap'],out['both']['gap_lower'])
        del sim

if __name__=='__main__':
    import sys
    main(*sys.argv[1:])
