"""Test and verify interpreter trajectories. One physical rollout per distinct reset and request."""
import sqlite3,sys,os,time,itertools,collections
import forward656 as apply
import navigate629 as nav
from navigate629 import ROOT,Path,hx,sha,put,load,panel,data,lang,lib,cold,cur,choose,play,sim
OUT=ROOT/'results/program/657'
config=apply.conf
def pin(a):
    sig=nav.pin(a);sig['files'].update(apply.pins(a)['files'])
    for p in (Path(__file__),Path(nav.__file__),Path(apply.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def dest(a):return OUT/a.m/a.fitted/str(a.at)
def decisions(a):
    msgs,stamp,origin=apply.access(a)
    _,banks,routes,examples,proof=apply.queries(a)
    assert stamp==proof
    batches={0:{}};calls={};trials={}
    for v,lines in msgs.items():
        trials[v]={}
        for arm,indices in routes.items():
            trial=trials[v][arm]={}
            bank=banks[proof['arms'][arm]['installed']]
            for key,line in indices.items():
                p=lib.decode(lines[line]['text'],bank)
                code=hx([0,key,p])
                job=dict(case=key,form=p)
                assert p and lib.emit(p)==lines[line]['text']
                assert batches[0].setdefault(code,job)==job
                trial[key]=code
                assert calls.setdefault(code,job)==job
            assert len(trial)==len(apply.public(a.at))
    refs=dict(asks=origin,plans=hx(calls),route=hx(trials))
    return dict(batch=batches,calls=calls,trials=trials,msgs=msgs,routes=routes,examples=examples),refs
def tests(a):
    info,refs=decisions(a)
    keys,qs=apply.win.window('three',a.at,True)
    where={hx(k):k for k in keys}
    questions={x['case']:x for x in qs}
    assert list(questions)==list(where)and set(where)=={r['case']for r in info['calls'].values()}
    assert qs==apply.win.window('three',a.at)
    actors={0:lib.remember(sum(apply.fit.early()[0],[]))}
    assert len(actors[0])==96 and not {x['case']for x in actors[0]}&set(where)
    refs.update(memory=hx(actors),resets=hx(qs),keys=hx(keys))
    info.update(where=where,questions=questions,actors=actors,keys=keys,qs=qs)
    return info,refs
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
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pin(a)
    info,refs=tests(a)
    loc=dest(a);d=loc/j
    if mode=='verify':
        z=load(d/'sealed.json')
        assert z['job']==j and z['args']==vars(a)and z['pins']==sig and z['refs']==refs
        assert sha(d/'paths.json')==z['paths'];prior=load(d/'paths.json')
    paths={};count=len(info['calls'])
    print(mode,'distinct',count,'of',len(info['keys'])*len(info['routes'])*len(info['msgs']),flush=True)
    with play.games(info['keys'],info['qs'])as env:
        for k,jobs in info['batch'].items():
            locator=lib.Locator('memory',info['actors'][k])
            for offset,block in lang.core.slices(list(jobs),'home'):
                keys=[info['where'][jobs[x]['case']]for x in block]
                init=env.start(keys)
                for key,(q,s)in zip(keys,init):
                    goal=info['questions'][hx(key)]
                    assert q==goal['q']and hx(s)==goal['reset']and goal['menu']==s['menu']
                forms=[jobs[x]['form']for x in block]
                if mode=='play':rows=lib.execute(env,keys,init,forms,locator)
                else:rows=sim.verify(env,keys,init,forms,locator,[prior[x]for x in block])
                env.finish()
                for x,row in zip(block,rows):
                    assert x not in paths and jobs[x]['case']==row['case']and row['steps']<=50
                    paths[x]=row
                if offset%120==0 or offset+len(block)==len(jobs):
                    print(mode,k,len(paths),count,round(time.monotonic()-tic,1),flush=True)
    assert set(paths)==set(info['calls'])and sig==pin(a)
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,refs=refs,args=vars(a),paths=put(d/'paths.json',paths),
             count=len(paths),seconds=time.monotonic()-tic)))
    else:
        assert paths==prior
        print('verified',put(loc/'checked.json',dict(job=job,origin=j,seal=sha(d/'sealed.json'),unique=len(paths),
              steps=sum(r['steps']for r in paths.values()),seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
