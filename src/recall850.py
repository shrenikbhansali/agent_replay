"""Seal lexical and E5 rankings for 1,169 additional public queries, no receipt of their outcomes."""
import sqlite3,os,sys,time,collections,functools,math
import lookup800 as encoder
import extend745 as extra
from lookup800 import orig,normal,hx,put,load,sha,ROOT,Path,np
OUT=ROOT/'results/program/850'
PLAN=ROOT/'notes/850_pre.md'
def pins():
    sig=encoder.pins()
    assert load(extra.LOCK)['pins']==extra.pins()
    for p in (Path(__file__),PLAN,Path(encoder.__file__),Path(extra.__file__),extra.LOCK,extra.OUT/'questions.json'):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def queries():
    docs={x['key']:x for x in orig.memory(3)}
    asks=extra.fetch('questions');assert all(set(z)=={'key','q'}for z in asks)
    questions={x['key']:x['q']for x in asks}
    assert len(questions)==1169 and len(docs)==100 and not set(questions)&set(docs)
    assert len({normal(x['q'])for x in asks+list(docs.values())})==len(questions)+len(docs)
    return docs,questions
def rank():
    docs,questions=queries();fn=encoder.net()
    qvec,qa=fn(questions,'query')
    dvec,db=fn({k:v['q']for k,v in docs.items()},'passage')
    keys=sorted(dvec);mat=np.stack([dvec[k]for k in keys])
    rows={};checks=collections.Counter()
    for k,x in sorted(questions.items()):
        y=qvec[k]
        scores=dict(zip(keys,mat@y,strict=True))
        ordered=sorted(keys,key=lambda u:(-scores[u],u))[:2]
        # Double-precision independent ranking with the stored unit vectors.
        q64=y.astype(float)
        exact={u:float(q64@dvec[u].astype(float))for u in keys}
        other=sorted(keys,key=lambda u:(-exact[u],u))[:2]
        assert max(abs(exact[u]-scores[u])for u in keys)<1e-6
        if ordered!=other:
            assert all(abs(exact[l]-exact[r])<2e-6 for l,r in zip(ordered,other))
            checks['near_tie']+=1
        near=[u['key']for u in orig.rank(3,x)]
        checks.update(top=int(ordered[0]==near[0]),both=int(set(ordered)==set(near)),
              identical=int(ordered==near),common=len(set(ordered)&set(near)))
        rows[k]=dict(E=ordered,W=near)
    return rows,dict(checks),[qa,db]
def audit(mode):
    assert mode in ('rank','verify')
    sig=pins();r,counts,fees=rank()
    assert sig==pins()
    job=os.environ['SLURM_JOB_ID'];print(mode,counts,fees,flush=True)
    if mode=='rank':
        OUT.mkdir(parents=True,exist_ok=False)
        print(put(OUT/'sealed.json',dict(sig=sig,job=job,stats=counts,fees=fees,rows=put(OUT/'rows.json',r))))
    else:
        p=OUT/'sealed.json';s=load(p)
        assert job!=s['job']and s['sig']==sig and counts==s['stats']and s['rows']==sha(OUT/'rows.json')
        assert load(OUT/'rows.json')==r
        print('verified',put(OUT/'checked.json',dict(job=job,digest=sha(p))))
@functools.lru_cache(None)
def read():
    p=OUT/'sealed.json';s=load(p)
    cert=load(OUT/'checked.json')
    assert cert['digest']==sha(p) and s['sig']==pins()and s['rows']==sha(OUT/'rows.json')
    r=load(OUT/'rows.json');mem,questions=queries()
    assert set(r)==set(questions)
    for k,z in r.items():
        assert all(len(r[k][v])==len(set(r[k][v]))==2 and set(r[k][v])<=set(mem)for v in 'EW')
        assert z['W']==[w['key']for w in orig.rank(3,questions[k])]
    return r,sha(OUT/'checked.json')
if __name__=='__main__':os.umask(0o077);audit(*sys.argv[1:])

