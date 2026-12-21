"""Assess jointly scheduled checkpoints with the 787 enrollment and room resamples."""
import sqlite3,os,sys,numbers
from types import SimpleNamespace
import paths804 as paths
from paths804 import copies,design,ref,prev,fit,ROOT,Path,hx,sha,put,load,lib,choose,cur,ARMS,view
import mark786 as baseline
import complete787 as paired
from mark786 import sheet,write,FIELDS
OUT=ROOT/'results/program/805'
dest=view(baseline.dest,OUT=OUT/'calls')
def pins(m,s):
    sig=view(baseline.pins,paths=paths)(m,s)
    for p in map(Path,[__file__,baseline.__file__,paired.__file__]):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
process=view(baseline.process,ARMS=ARMS)
collect=view(baseline.grade,paths=paths,ARMS=ARMS,process=process)
grade=view(baseline.main,grade=collect,pins=pins,dest=dest)
input_rows=view(paired.input_rows,grade=SimpleNamespace(pins=pins,dest=dest),ARMS=ARMS)
arrange=view(paired.arrange,ARMS=ARMS)
def plan():
    return {k:v for k,v in paired.plan().items()if set(v)<=set(ARMS)}
analyze=view(paired.analyze,plan=plan,ARMS=ARMS,arrange=arrange)
estimate=view(paired.main,analyze=analyze,input_rows=input_rows,OUT=OUT,__file__=__file__)
def selftest(m,s):
    # Use completed 787 results with the same five arms as a test fixture.
    rows,_,_=paired.input_rows(m,s)
    subset={key:{k:v[k]for k in ARMS}for key,v in rows.items()}
    stats=analyze(m,s,subset)
    def same(ref,q):
        assert set(q)==set(ref)
        for k,v in q.items():
            if isinstance(v,numbers.Real):assert abs(v-float(ref[k]))<1e-10,(k,v,ref[k])
            else:assert v==ref[k],(k,v,ref[k])
    for metric in ('means','effects','byorder','release','overlap'):
        saved=sheet(paired.OUT/m/s/(metric+'.csv'))
        keep=[x for x in saved if (x.get('arm','B')in ARMS and x.get('contrast','A-M')in plan())]
        assert len(keep)==len(stats[metric])and len(keep)>0
        for q,r in zip(stats[metric],keep,strict=True):same(r,q)
        print('reproduced',m,s,metric,len(keep),flush=True)
    a=paths.config(m,s,'12345')
    sig=pins(m,s)
    assert 'src/matched803.py'in sig['files']and 'src/score805.py'in sig['files']
    assert paths.dest(a)!=paths.prior_impl.dest(a)and copies.dest(a)!=copies.previous.dest(a)
    assert copies.folder(a,'0')!=copies.previous.folder(a,'0')
    print('all checks passed',m,s)
if __name__=='__main__':
    os.umask(0o077)
    {'check':selftest,'grade':grade,'estimate':estimate}[sys.argv[1]](*sys.argv[2:])
