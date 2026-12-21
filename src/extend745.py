"""Seal an additional request panel per tool from the previously unused STE training rows."""
import sqlite3,sys,os,collections,json,itertools
from pathlib import Path
import batch709 as original
from batch709 import ROOT,hx,sha,put,load,normal
OUT=ROOT/'results/program/745'
PLAN=ROOT/'notes/745_pre.md'
LOCK=OUT/'checked.json'
def pins():
    assert load(original.LOCK)['pins']==original.pins()
    return {str(q.resolve().relative_to(ROOT)):sha(q)for q in (Path(__file__),PLAN,original.LOCK,original.CERT,Path(original.__file__),Path(original.src.__file__))}
def choose():
    rows,registry,_=original.src.gather()
    assert hx(rows)==load(original.CERT)['data']
    assert hx(registry)==load(original.CERT)['ids']
    older=original.split()
    for i in range(4):
        for key in ('fit','public','truth','retain','menu'):
            assert original.fetch(key,i)==older[key+'/'+str(i)]
    used={q['key']for i in range(4)for tag in ('public','fit')for q in original.fetch(tag,i)}
    before={normal(q['q'])for i in range(4)for tag in ('public','fit')for q in original.fetch(tag,i)}
    assert len(used)==len(before)==2000
    selected=[];support={}
    for method in sorted(registry):
        group=original.order([e for e in rows if e['action']==method])
        assert all(e['key']in used for e in group[:40])
        new=group[40:64]
        assert 8<=len(new)<=24
        support[hx(method)]=len(new)
        selected.extend(new)
    assert len(support)==50
    assert len(selected)==len({x['key']for x in selected})==len({normal(x['q'])for x in selected})
    assert all(x['key']not in used and normal(x['q'])not in before for x in selected)
    ordered=sorted(selected,key=lambda x:hx([17745,'blind',x['key']]))
    query=[dict(key=x['key'],q=x['q'])for x in ordered]
    truth=[{k:x[k]for k in ('key','action','args','at')}for x in ordered]
    return dict(questions=query,reference=truth),support
def fetch(tag):
    assert tag in ('questions','reference')
    path=OUT/(tag+'.json')
    assert sha(path)==load(LOCK)['files'][tag]
    return load(path)
def run(mode):
    assert mode in ('split','check')
    p=pins()
    files,n=choose()
    job=os.environ['SLURM_JOB_ID']
    assert pins()==p
    paths={k:OUT/(k+'.json')for k in files}
    if mode=='split':
        stamps={k:put(paths[k],x)for k,x in files.items()}
        print('created',put(OUT/'manifest.json',dict(code=p,files=stamps,job=job,counts=n)))
    else:
        manifest=load(OUT/'manifest.json')
        assert manifest['code']==p and n==manifest['counts']and manifest['job']!=job
        for k,x in files.items():
            assert sha(paths[k])==manifest['files'][k]and load(paths[k])==x
        print('checked',len(n),sum(n.values()),min(n.values()),max(n.values()))
        print('verified',put(LOCK,dict(pins=p,files=manifest['files'],job=job,counts=n,source=sha(OUT/'manifest.json'))))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
