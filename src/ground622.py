"""Charge one full game to every call. Evaluate deterministic duplicates once per arm group."""
import sqlite3,sys,time,os
import cross621 as cross
import execute602 as sim
from cross621 import ROOT,Path,sha,hx,load,put,lib,data,lang,mix
OUT=ROOT/'results/program/622'
def dest(a):return OUT/a.m/a.clean/a.mixed/a.decoder
def pin(a):
    return dict(actors=cross.pins(a),scripts={q.name:sha(q)for q in (Path(__file__),Path(cross.__file__),Path(sim.__file__))})
def tests(a):
    lines,ref=cross.access(a)
    goals={x['key']:x for x in data.evaluation()}
    lookup={hx(k):k for k in lang.src.frame.requests('home','probe')}
    assert len(lookup)==120 and list(lookup)==list(goals)
    bank=lib.verified()
    jobs={};by={}
    assert len(lines)==28
    for k in goals:
        for v,output in sorted(lines.items()):
            s=output[k]['text'];form=lib.decode(s,bank)
            if a.decoder=='syntax':assert form and lib.emit(form)==s
            code=hx([k,form])
            assert jobs.setdefault(code,(k,form))==(k,form)
            by.setdefault(v,{})[k]=code
    refs=dict(lines=ref,goals=hx(goals),catalogue=hx(bank),routes=hx(by),jobs=hx(jobs))
    return (lines,goals,lookup,jobs,by),refs
def checked(a):
    d=dest(a);q=d/'checked.json';u=load(q);p=d/u['origin']
    z=load(p/'sealed.json')
    assert u['seal']==sha(p/'sealed.json')and z['job']==u['origin']and z['pins']==pin(a)
    assert sha(p/'paths.json')==z['paths']and z['args']==vars(a)
    bundle,refs=tests(a)
    assert z['refs']==refs
    return bundle,load(p/'paths.json'),sha(q)
def run(mode,*args):
    assert mode in ('play','verify')
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='verify':j,*args=args
    else:j=job
    a=cross.config(*args);sig=pin(a)
    (lines,goals,lookup,jobs,by),refs=tests(a)
    loc=dest(a);d=loc/j
    if mode=='verify':
        z=load(d/'sealed.json')
        assert z['job']==j and z['args']==vars(a)and z['pins']==sig and z['refs']==refs
        assert sha(d/'paths.json')==z['paths'];prior=load(d/'paths.json')
    paths={};locator=lib.Locator('hand',[])
    print(mode,'distinct',len(jobs),'of',len(goals)*len(lines),flush=True)
    with lang.live_language('0')('home',list(lookup.values()))as env:
        for offset,block in lang.core.slices(list(jobs),'home'):
            keys=[lookup[jobs[k][0]]for k in block]
            init=env.start(keys)
            for key,(q,s)in zip(keys,init):
                assert q==goals[hx(key)]['q']and hx(s)==goals[hx(key)]['reset']
            forms=[jobs[k][1]for k in block]
            if mode=='play':rows=lib.execute(env,keys,init,forms,locator)
            else:rows=sim.verify(env,keys,init,forms,locator,[prior[k]for k in block])
            env.finish()
            for k,row in zip(block,rows):
                assert k not in paths and jobs[k][0]==row['case']and row['steps']<=50
                paths[k]=row
            if offset%96==0 or len(paths)==len(jobs):
                print(mode,len(paths),len(jobs),round(time.monotonic()-start,1),flush=True)
    assert set(paths)==set(jobs)and sig==pin(a)
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,refs=refs,args=vars(a),paths=put(d/'paths.json',paths),
             count=len(paths),seconds=time.monotonic()-start)))
    else:
        assert paths==prior
        print('verified',put(loc/'checked.json',dict(job=job,origin=j,seal=sha(d/'sealed.json'),unique=len(paths),
               steps=sum(r['steps']for r in paths.values()),seconds=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
