"""Execute new actions in the same 15 household settings. Reuse only a certified identical path."""
import sqlite3,sys,os,functools,collections,time
import copy784 as copies
import release754 as prior
from release754 import game,joint
from copy784 import design,ref,prev,fit,ROOT,Path,hx,sha,put,load,lib,choose
from house783 import cur,ARMS
OUT=ROOT/'results/program/785'
def config(m,s,*args):
    part,=args
    assert part in ('12345','123','45','1','2','3','4','5')
    a=copies.config(m,s,'B');a.part=part
    return a
def dest(a):return OUT/a.m/a.order/a.part
def pin(a):
    sig=copies.pins(a)
    sig['files'].update(prior.pin(prior.config('olmo7',a.order,'123'))['files'])
    for x in (Path(__file__),Path(prior.__file__),Path(copies.__file__)):
        sig['files'][str(x.resolve().relative_to(ROOT))]=sha(x)
    return sig
@functools.lru_cache(None)
def history(s,part):
    old=prior.config('olmo7',s,part)
    # Reconstruct old path identifiers and public state using the original receipt and its code.
    p=prior.dest(old);q=p/'checked.json';z=load(q);d=p/z['origin'];seal=load(d/'sealed.json')
    assert sha(d/'sealed.json')==z['seal']and seal['job']==z['origin']and seal['args']==vars(old)and seal['pins']==prior.pin(old)
    assert sha(d/'paths.json')==seal['paths']
    obj,cert=prior.tests(old)
    assert cert==seal['refs']
    paths=load(d/'paths.json');assert set(paths)==set(obj['calls'])and len(paths)==z['unique']
    return obj,paths,sha(q)
def action_table(s,k,lines):
    i=int(k)
    msgs,routes,bank,mem,near,index=ref.material(s,i)
    users=ref.entries(s,i)
    assert len(users)==84*(i+1)
    slots={};trials={};digests={}
    for v in ARMS:
        out=lines[v][k]
        assert set(out)==set(msgs)
        for view in ref.VIEWS:
            per=trials[v+view]={}
            for x in users:
                u=x['case'];key=routes[u][view];prediction=out[key]
                assert digests.setdefault(key,prediction['digest'])==prediction['digest']
                f=lib.decode(prediction['text'],bank);assert f and lib.emit(f)==prediction['text']
                code=hx([k,u,f]);job=dict(case=u,form=f)
                assert slots.setdefault(code,job)==job
                per[u]=code
    return slots,trials,index
def checked_models(a):
    lines={};models={};seals={}
    for v in ARMS:
        lines[v],models[v],seals[v]=copies.access(copies.config(a.m,a.order,v))
        assert len(lines[v])==5 and models[v]['history']==models['B']['history']
        assert [b['start']for b in models[v]['bills']]==[b['start']for b in models['B']['bills']]
    return lines,models,seals
def collect(a):
    lines,models,seals=checked_models(a)
    batch={};calls={};trials={};actors={};indices={};reuse={};refs={};counts={}
    for k in a.part:
        i=int(k)
        oldpart='123'if i<=3 else'45'
        original,cache,receipt=history(a.order,oldpart)
        refs[oldpart]=receipt
        slots,trials[k],indices[k]=action_table(a.order,k,lines)
        assert indices[k]==models['B']['bills'][i-1]['serve']['index']
        actors[k]=lib.remember(sum([fit.released(a.order,j)for j in range(i+1)],[]))
        assert actors[k]==original['actors'][k]
        assert not set(slots)&set(calls)
        users=ref.entries(a.order,i)
        for x in users:
            u=x['case']
            assert x==original['questions'][u]and hx(original['where'][u])==u
        for h,job in slots.items():
            if h in cache:
                assert job==original['batch'][k][h]and cache[h]['case']==job['case']
                reuse[h]=cache[h]
        calls.update(slots);batch[k]={h:x for h,x in slots.items()if h not in reuse}
        counts[k]=dict(full=len(slots),new=len(batch[k]),reused=len(slots)-len(batch[k]))
    qs=ref.entries(a.order,max(map(int,a.part)))
    questions={x['case']:x for x in qs}
    raw=cur.release('keys');where={k:raw[k]for k in questions}
    keys=list(where.values())
    assert all(hx(v)==u for u,v in where.items())
    pending={k:v for k,v in calls.items()if k not in reuse}
    assert len(pending)==sum(map(len,batch.values()))
    bundle=dict(batch=batch,calls=pending,trials=trials,actors=actors,questions=questions,where=where,keys=keys,qs=qs)
    cert=dict(models=seals,prior=refs,counts=counts,decisions=hx(calls),active=hx(pending),index=indices,
              routing=hx(trials),cache=hx(reuse),memory=hx(actors),questions=hx(qs),keys=hx(keys))
    return bundle,cert,reuse,lines,models,calls
def tests(a):
    info,cert,*_=collect(a)
    print('plans',cert['counts'],flush=True)
    return info,cert
def checked(a):
    h=dest(a);q=h/'checked.json';check=load(q)
    d=h/check['origin'];seal=load(d/'sealed.json')
    assert sha(d/'sealed.json')==check['seal']and seal['job']==check['origin']and seal['args']==vars(a)and seal['pins']==pin(a)
    assert sha(d/'paths.json')==seal['paths']
    info,cert,reuse,lines,models,calls=collect(a)
    assert seal['refs']==cert
    new=load(d/'paths.json')
    assert set(new)==set(info['calls'])and not set(new)&set(reuse)and len(new)==check['unique']
    ways={**reuse,**new};assert set(ways)==set(calls)
    return dict(outcomes=ways,slots=calls,plans=info['trials'],lines=lines,models=models,counts=cert['counts'],stamp=sha(q))
def main(mode,*args):
    if mode=='count':
        a=config(*args);tests(a);return
    simulate=joint.view(game.run,config=config,pin=pin,tests=tests,dest=dest)
    simulate(mode,*args)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
