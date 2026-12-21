"""Curator only. Check openings at simulator reset and export per-block observations."""
import sqlite3,sys,os,collections,time
import cold625 as first
import cold648 as second
import play626 as play
from split647 import ROOT,Path,hx,sha,put,load,lang,policy,wording,lessons,panel,own,src,t,audit
OUT=ROOT/'results/program/655'
DOC=ROOT/'notes/655_pre.md'
LOCK=OUT/'verified.json'
CUTS=(0,3,8,32,64,96,116)
SPEC={'four':(first,'AB'),'three':(second,'CHR')}
def pin():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in
        (Path(__file__),DOC,first.cur.LOCK,second.cur.LOCK,Path(play.__file__),Path(first.__file__),Path(second.__file__),Path(lang.__file__),Path(wording.__file__))}
def dest(v,k):return OUT/v/str(k)
def get(v,k,kind='questions'):
    assert v in SPEC and k in CUTS[:-1]and kind in ('questions','keys')
    proof=load(LOCK);p=dest(v,k)/(kind+'.json')
    assert proof['pins']==pin()and sha(p)==proof['files'][str(p.relative_to(OUT))]
    return load(p)
def window(v,k,keys=False):
    rows=get(v,k);m=len(SPEC[v][1])
    assert len(rows)==len(set(x['case']for x in rows))==(CUTS[CUTS.index(k)+1]-k)*m
    assert all(set(x)=={'q','case','menu','obs','reset'}for x in rows)
    if keys:
        names=get(v,k,'keys')
        assert [hx(z)for z in names]==[x['case']for x in rows]
        return names,rows
    return rows
def run():
    tick=time.monotonic();pins=pin();groups,desc=audit.enrolled()
    lookup={hx(k):k for k in groups['warm']+groups['acquire']}
    assert len(lookup)==696
    releases={};cohorts={};allrows={}
    for v,(cold,codes) in SPEC.items():
        earlier=sum(cold.prefix(),[])
        hist={x['case']for x in earlier}
        assert len(hist)==len(earlier)
        for k,h in zip(CUTS,CUTS[1:]):
            rows=[cold.release('later/'+s+str(i))for i in range(k+1,h+1)for s in codes]
            keys=[r['case']for r in rows]
            assert not hist&set(keys) and len(keys)==len(set(keys))
            hist.update(keys)
            for x in rows:assert allrows.setdefault(x['case'],x)==x
            releases[v,k]=[lookup[j]for j in keys]
        assert hist==set(lookup)
        cohorts[v]=set(r for r in hist if r not in {x['case']for x in earlier})
    # Disjoint from the recurring evaluation panel in both enrollment orders.
    assert set(lookup).isdisjoint(set(map(hx,groups['probe'])))
    keys=[k for k in lookup.values()if hx(k) in allrows]
    names={k:allrows[hx(k)]['q']for k in keys}
    prompts={}
    with wording.native(names)as workers:
        env=lang.Session('home',workers,names)
        for i,block in lang.core.slices(keys,'home'):
            out=env.start(block)
            for name,(q,s)in zip(block,out):
                code=hx(name);row=allrows[code];steps=row['steps']
                assert q==names[name]==lessons.human(desc[code])and not s['end']and s['score']==0
                if steps:assert steps[0]['obs']==s['obs']and steps[0]['menu']==s['menu']
                prompts[code]=dict(case=code,q=q,obs=s['obs'],menu=s['menu'],reset=hx(s))
            if len(prompts)%96==0:print('open',len(prompts),round(time.monotonic()-tick,2),flush=True)
    assert set(prompts)==set(allrows)and pin()==pins
    files={}
    for (v,k),names in releases.items():
        for kind,items in [('keys',names),('questions',[prompts[hx(n)]for n in names])]:
            p=dest(v,k)/(kind+'.json')
            files[str(p.relative_to(OUT))]=put(p,items)
    print('verified',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=pins,files=files,unique=len(prompts),
          overlap=len(set.intersection(*cohorts.values())),seconds=time.monotonic()-tick)))
    for v,k in releases:window(v,k,True)
if __name__=='__main__':
    os.umask(0o077);run()
