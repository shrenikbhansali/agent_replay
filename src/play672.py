"""Actual text-game paths for prequential calls. Never merge two wordings of a game."""
import sqlite3,sys,os,time,itertools,collections
import online671 as fit
from online671 import ROOT,Path,hx,sha,put,load,lib,lang,source
from navigate629 import sim,play
OUT=ROOT/'results/program/672'
ARMS=['1M','1L','7M','7L']
def config(code,arm):
    return fit.config('olmo'+arm[0],code,arm[1])
def pin(code):
    a=config(code,'1M')
    state=play.pin(a)
    state['files'].update(fit.pins(a)['files'])
    for p in map(Path,[__file__,fit.__file__,sim.__file__,play.__file__,source.cur.__file__,lib.__file__]):
        state['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return state
def decisions(code,arms=ARMS):
    calls={};tables={};refs={};routes={};groups=collections.defaultdict(dict)
    qs=[fit.request(code,i)for i in range(24)]
    questions={x['key']:x for batch in qs for x in batch}
    assert len(questions)==792
    for arm in arms:
        tables[arm],refs[arm]=fit.confirmed(config(code,arm))
        route=routes[arm]={}
        for i,table in enumerate(tables[arm]):
            assert set(table['routes'])=={x['key']for x in qs[i]}
            seen,bank,mem,_=fit.prefix(code,i)
            for x in qs[i]:
                k=x['key'];u=x['case']
                v=0 if k==hx([10670,u,0])else 1
                assert k==hx([10670,u,v])
                decision=table['routes'][k];assert u==decision['case']and decision['seen']==int(u in seen)
                row=route[k]={}
                for tag in 'OLH':
                    ref=decision['routes'][tag]['prompt']
                    msg=table['proposals'][ref]['text']
                    p=lib.decode(msg,bank);assert p and lib.emit(p)==msg
                    key=hx([i,k,p]);row[tag]=key
                    rec=dict(case=u,req=k,form=p)
                    assert calls.setdefault(key,rec)==rec
                    groups[v,i][key]=rec
                if not decision['seen']:assert row['L']==row['H']
        assert len(route)==792
    return dict(tables=tables,routes=routes,calls=calls,groups=groups,qs=qs,questions=questions),dict(actors=refs,paths=hx(calls),routes=hx(routes),requests=hx(qs))
def tests(code):
    info,refs=decisions(code)
    where=source.cur.release('keys')
    assert len(where)==696 and all(hx(path)==u for u,path in where.items())
    # Use only the first experience with each trial. The three orders within a family
    # all agree on the first appearances, hence on location evidence at its endpoint.
    actors={i:lib.remember(list(fit.prefix(code,i)[0].values()))for i in range(24)}
    for i,history in actors.items():
        assert len(history)==len({r['case']for r in history})<=96
        if i%4==3:
            assert actors[i]==lib.remember(list(fit.prefix(code[0]+'D',i)[0].values()))
    refs.update(locations=hx(actors),games=hx(where))
    info.update(actors=actors,where=where)
    return info,refs
def checked(code):
    d=OUT/code;p=d/'checked.json';u=load(p);loc=d/u['origin'];z=load(loc/'sealed.json')
    assert u['seal']==sha(loc/'sealed.json')and z['job']==u['origin']and z['code']==code and z['pins']==pin(code)
    assert z['paths']==sha(loc/'paths.json')
    info,refs=tests(code)
    assert z['refs']==refs
    return info,load(loc/'paths.json'),sha(p)
def main(mode,*args):
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    assert mode in ('play','verify')
    if mode=='verify':j,code=args
    else:j=job;code,=args
    loc=OUT/code;d=loc/j;sig=pin(code)
    info,refs=tests(code)
    if mode=='verify':
        z=load(d/'sealed.json')
        assert z['job']==j and z['code']==code and z['pins']==sig and z['refs']==refs and z['paths']==sha(d/'paths.json')
        prior=load(d/'paths.json')
    paths={};count=len(info['calls'])
    print(mode,code,'distinct',count,'of',len(ARMS)*3*792,flush=True)
    for v in (0,1):
        blocks=[(i,info['groups'][v,i])for i in range(24)if (v,i)in info['groups']]
        bycase={}
        for _,jobs in blocks:
            for z in jobs.values():
                q=info['questions'][z['req']]
                assert bycase.setdefault(z['case'],q)==q
        universe=[info['where'][u]for u in bycase]
        with play.games(universe,list(bycase.values()))as env:
            for i,jobs in blocks:
                locator=lib.Locator('memory',info['actors'][i])
                for _,block in lang.core.slices(list(jobs),'home'):
                    keys=[info['where'][jobs[k]['case']]for k in block]
                    init=env.start(keys)
                    for k,(goal,s)in zip(block,init,strict=True):
                        q=info['questions'][jobs[k]['req']]
                        assert goal==q['q']and s['menu']==q['menu']and s['obs']==q['obs']and not s['end']and s['score']==0
                    forms=[jobs[k]['form']for k in block]
                    if mode=='play':rows=lib.execute(env,keys,init,forms,locator)
                    else:rows=sim.verify(env,keys,init,forms,locator,[prior[k]for k in block])
                    env.finish()
                    for k,row in zip(block,rows,strict=True):
                        assert k not in paths and row['case']==jobs[k]['case'] and row['mission']==hx(info['questions'][jobs[k]['req']]['q'])
                        paths[k]=row
                print(mode,v,i,len(paths),count,round(time.monotonic()-tic,2),flush=True)
    assert set(paths)==set(info['calls'])and pin(code)==sig
    if mode=='play':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,refs=refs,code=code,
           paths=put(d/'paths.json',paths),count=count,elapsed=time.monotonic()-tic)))
    else:
        assert paths==prior
        print('verified',put(loc/'checked.json',dict(job=job,origin=j,seal=sha(d/'sealed.json'),unique=count,
              steps=sum(r['steps']for r in paths.values()),elapsed=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
