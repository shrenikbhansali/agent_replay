"""Release EvoHarnessBench adaptation histories. Only the curator and the grader see probe annotations."""
import sqlite3,sys,os,json,functools,collections
from trace499 import ROOT,Path,hx,put,sha
import catalogue699 as audit
from catalogue699 import src,PLAN
OUT=ROOT/'results/program/701'
DOC=ROOT/'notes/701_pre.md'
LOCK=OUT/'verified.json'
SEED=10701
DS=tuple(PLAN)
def load(p):return json.loads(p.read_bytes())
def pins():
    p=audit.OUT/'verified.json';q=ROOT/'results/program/700/verified.json'
    assert sha(p)==load(q)['source']and load(p)['revision']==src.REV
    return {str(f.resolve().relative_to(ROOT)):sha(f)for f in [DOC,p,q,Path(__file__),Path(audit.__file__),
          Path(src.__file__),ROOT/'src/trace499.py']}
def folder(d,fold,s):
    assert d in DS and fold in (0,1)and 1<=s<=len(PLAN[d][0])
    return OUT/d/str(fold)/str(s)
@functools.lru_cache(None)
def get(d,fold,s,key):
    assert key in ('public','truth','teach','menu')
    p=folder(d,fold,s)/(key+'.json')
    assert sha(p)==load(LOCK)['files'][str(p.relative_to(OUT))]
    return load(p)
def packet(r):
    return dict(key=r['k'],q=r['q'],stage=r['stage'])
def main():
    assert not LOCK.exists()
    proof=load(audit.OUT/'verified.json');files={};counts=[];trials=set();delivered=collections.Counter()
    for d,s,n,m,rel,p,e in src.records():
        assert sha(p)==proof['sources'][rel]
        rows=audit.load(p,d,s)
        menu=rows[0]['menu'];bank=set(menu)
        assert all(r['menu']==menu for r in rows)
        assert len(bank)==len(menu)==m and n==len(rows)
        assert not trials&{x['k']for x in rows}
        trials.update(x['k']for x in rows)
        assignment={r['k']:(s-1+j)%2 for j,r in enumerate(sorted(rows,key=lambda x:hx([SEED,'assign',x['k']])))}
        for f in range(2):
            teach=[];observed=[];truth={}
            for r in rows:
                required=sorted(set(r['target']))
                assert set(required)<bank and required
                if assignment[r['k']]==f:
                    observed.append(packet(r));truth[r['k']]=required
                    delivered[r['k']]+=1
                else:teach.append(dict(packet(r),target=required))
            assert abs(len(teach)-len(observed))<=1 and len(observed)+len(teach)==n
            for k,data in dict(teach=teach,public=observed,truth=truth,menu=menu).items():
                q=folder(d,f,s)/(k+'.json')
                files[str(q.relative_to(OUT))]=put(q,data)
            counts.append(dict(domain=d,fold=f,stage=s,train=len(teach),probes=len(observed),width=len(menu)))
    assert set(delivered.values())=={1}and len(delivered)==len(trials)==194
    checks=[]
    for d in DS:
        for f in (0,1):
            rows=[z for z in counts if z['domain']==d and z['fold']==f]
            train=sum(z['train'] for z in rows);probe=sum(z['probes']for z in rows)
            checks.append([d,f,train,probe,max(0,train-16)])
    print(checks,flush=True)
    print('release',put(LOCK,dict(pins=pins(),files=files,stages=counts,folds=checks,job=os.environ['SLURM_JOB_ID'])))
    for d in DS:
        for f in (0,1):
            a=set();b=set();before=set()
            for s in range(1,len(PLAN[d][0])+1):
                pool=get(d,f,s,'teach');obs=get(d,f,s,'public');goal=get(d,f,s,'truth')
                assert {r['key']for r in obs}==set(goal)=={r['key']for r in get(d,1-f,s,'teach')}
                assert all(set(r)=={'key','q','stage'}for r in obs)
                a.update(r['key']for r in pool);b.update(goal)
                assert not a&b
                menu=set(get(d,f,s,'menu'))
                assert before<menu and all(set(t)<=menu for t in goal.values())
                before=menu
    print('rechecked',sha(LOCK))
if __name__=='__main__':
    os.umask(0o077);main()
