"""Execute predicted calls in ALFWorld and verify every actual game command."""
import sqlite3,sys,os,time,itertools,collections
import held665 as apply
import navigate629 as nav
from navigate629 import ROOT,Path,hx,sha,put,load,panel,data,lang,lib,play,sim
OUT=ROOT/'results/program/666'
config=apply.conf
def pin(a):
    sig=nav.pin(a);sig['files'].update(apply.pins(a)['files'])
    for f in (__file__,nav.__file__,apply.__file__,sim.__file__,play.__file__):
        p=Path(f).resolve();sig['files'][str(p.relative_to(ROOT))]=sha(p)
    return sig
def dest(a):return OUT/a.m/a.order/a.label
def decisions(a):
    msgs,stamp,origin=apply.access(a)
    _,banks,routes,examples,proof=apply.queries(a)
    assert stamp==proof
    batches={str(j):{}for j in range(6)};calls={};trials={}
    for v,lines in msgs.items():
        i=v[-1];bank=banks[i];trials[v]={}
        for arm,indices in routes[i].items():
            trial=trials[v][arm]={}
            for key,line in indices.items():
                p=lib.decode(lines[line]['text'],bank)
                code=hx([i,key,p])
                job=dict(case=key,form=p)
                assert p and lib.emit(p)==lines[line]['text']
                assert batches[i].setdefault(code,job)==job
                trial[key]=code
                assert calls.setdefault(code,job)==job
            assert len(trial)==116+420*(i=='5')
    refs=dict(asks=origin,plans=hx(calls),route=hx(trials))
    return dict(batch=batches,calls=calls,trials=trials,msgs=msgs,routes=routes,examples=examples),refs
def tests(a):
    info,refs=decisions(a)
    qs=sum([apply.public(a.order,i)for i in range(6)],[])
    questions={x['case']:x for x in qs}
    where=apply.cur.release('keys')
    assert len(qs)==len(questions)==len(where)==696 and set(questions)==set(where)=={r['case']for r in info['calls'].values()}
    keys=[where[q]for q in questions]
    assert all(q==hx(name)for q,name in where.items())
    actors={str(i):lib.remember(sum([apply.fit.released(a.order,j)for j in range(i+1)],[]))for i in range(6)}
    for i,history in actors.items():
        assert all(x['case']in {r['case']for t in range(int(i)+1)for r in apply.public(a.order,t)[:32]}for x in history)
        assert 28<=len(history)<=96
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
    print(mode,'distinct',count,'of',sum(len(b)for arms in info['trials'].values()for b in arms.values()),flush=True)
    with play.games(info['keys'],info['qs'])as env:
        for k,jobs in info['batch'].items():
            locator=lib.Locator('memory',info['actors'][k])
            for offset,block in lang.core.slices(list(jobs),'home'):
                keys=[info['where'][jobs[x]['case']]for x in block]
                init=env.start(keys)
                for key,(q,s)in zip(keys,init):
                    goal=info['questions'][hx(key)]
                    assert q==goal['q']and s['obs']==goal['obs'] and not s['end'] and s['score']==0and goal['menu']==s['menu']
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
