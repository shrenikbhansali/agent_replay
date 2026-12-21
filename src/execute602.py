"""Evaluate sealed learned calls on the real game interface, with independent trace checking."""
import sqlite3,os,sys,time,collections,functools
import ask599 as ask
from ask599 import ROOT,Path,put,load,hx,sha,data,lang,lib,NS
OUT=ROOT/'results/program/602'
OPTIONS=('hand','memory')
def dest(a):return OUT/a.m/a.fit/a.language
def pin(a):
    return dict(protocol=ask.pins(a.m),files={p.name:sha(p)for p in (Path(__file__),Path(ask.__file__))})
def copy_rows(a,prompts,hist):
    lines={};keys={}
    for v in data.ALL:
        stages=data.training(hist,a.m,v);examples=ask.store(stages,ask.endpoint(v))
        assert len(examples)==96
        z={}
        for x in prompts:
            k=x['key'];record,=data.neighbors(x['q'],examples,1)
            assert k not in {s['key']for s in examples}
            z[k]=dict(text=record['call'],inputs=0,outputs=0,origin=record['key'])
        lines[v+'1']=z;keys[v]=hx(examples)
    assert lines['W1']==lines['B1']
    return lines,keys
def requests(a):
    lines,stamp=ask.verified(a)
    bank,hist=data.verified()
    prompts,mark=ask.requests(a)
    copies,keys=copy_rows(a,prompts,hist)
    assert not lines.keys()&copies.keys()
    lines.update(copies)
    goals={x['key']:x for x in prompts}
    assert all(set(r)==set(goals)for r in lines.values())
    lookup={hx(k):k for k in lang.src.frame.requests('home','probe')}
    assert len(lookup)==120 and list(lookup)==list(goals)
    jobs={};index={}
    for k,x in goals.items():
        for v,outputs in sorted(lines.items()):
            row=outputs[k];p=lib.decode(row['text'],bank)
            if v[1]=='1':assert p and lib.emit(p)==row['text']
            # The locator and language are held constant for each execution batch.
            code=hx([k,p])
            task=dict(case=k,form=p)
            assert jobs.setdefault(code,task)==task
            index.setdefault(v,{})[k]=code
    demonstrations,proof=lib.audit.actions('initial')
    assert lib.learn(demonstrations)==bank
    memory=lib.remember(demonstrations)
    assert len(memory)==96 and not set(q['case']for q in memory)&set(goals)
    refs=dict(ask=stamp,reset=mark,history=keys,memory=hx(memory),route=hx(index),queue=hx(jobs),lines=hx(lines))
    return lines,goals,lookup,memory,jobs,index,refs
def verify(env,keys,init,forms,locator,rows):
    # One independent forward simulation driven by the recorded commands.
    live={i:s for i,(q,s)in enumerate(init)}
    for i,row in enumerate(rows):
        assert row['case']==hx(keys[i]) and row['mission']==hx(init[i][0]) and row['first']==hx(live[i])
        assert row['steps']==len(row['path'])<=50 and row['invalid']==sum(1-z['legal']for z in row['path'])
        assert forms[i] or not row['steps'] and row['reason']=='parse failure'
    for j in range(max(row['steps']for row in rows)):
        moves={}
        for i,row in enumerate(rows):
            if j>=row['steps']:continue
            q=row['path'][j]
            assert not live[i]['end']and hx(live[i])==q['before']
            assert q['legal']==int(q['cmd']in live[i]['menu'])
            moves[i]=q['cmd']
        new=env.step(live,moves)
        assert set(new)==set(moves)
        for i,y in new.items():assert hx(y)==rows[i]['path'][j]['after']
        live.update(new)
    for i,row in enumerate(rows):
        assert row['win']==int(live[i]['end'])==int(live[i]['score'])==int(row['reason']=='solved')
    return rows
def access(a):
    z=dest(a);f=z/'verified.json';doc=load(f)
    b=z/doc['origin'];seal=load(b/'seal.json')
    assert doc['file']==sha(b/'seal.json') and seal['job']==doc['origin']and seal['args']==vars(a)
    assert seal['pins']==pin(a) and seal['paths']==sha(b/'paths.json')
    values=requests(a)
    assert seal['refs']==values[-1]
    return values,load(b/'paths.json'),sha(f)
def main(mode,*args):
    assert mode in ('play','verify')
    t=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='verify':original,*args=args
    else:original=job
    a=ask.config(*args)
    sig=pin(a)
    lines,goals,lookup,memory,jobs,index,refs=requests(a)
    codes=list(jobs)
    folder=dest(a)/original
    if mode=='verify':
        seal=load(folder/'seal.json')
        assert seal['job']==original and seal['pins']==sig and seal['args']==vars(a)
        assert seal['refs']==refs and seal['paths']==sha(folder/'paths.json')
        prior=load(folder/'paths.json')
    print(mode,'unique',len(codes),'of',sum(map(len,index.values())),flush=True)
    report={}
    with lang.live_language(a.language)('home',list(lookup.values()))as env:
        for option in OPTIONS:
            locator=lib.Locator(option,memory);paths=report[option]={}
            for offset,block in lang.core.slices(codes,'home'):
                keys=[lookup[jobs[k]['case']]for k in block]
                init=env.start(keys)
                for key,(q,s) in zip(keys,init):
                    public=goals[hx(key)]
                    assert q==public['q']and hx(s)==public['reset']
                forms=[jobs[k]['form']for k in block]
                if mode=='play':rows=lib.execute(env,keys,init,forms,locator)
                else:rows=verify(env,keys,init,forms,locator,[prior[option][k]for k in block])
                env.finish()
                for k,row in zip(block,rows):
                    assert k not in paths and row['case']==jobs[k]['case']
                    paths[k]=row
                if offset%96==0 or len(paths)==len(jobs):
                    print(mode,option,len(paths),len(jobs),round(time.monotonic()-t,1),flush=True)
            assert set(paths)==set(codes)
    assert sig==pin(a)
    if mode=='play':
        print('locked',put(folder/'seal.json',dict(job=job,pins=sig,args=vars(a),refs=refs,paths=put(folder/'paths.json',report),
                   seconds=time.monotonic()-t)))
    else:
        assert report==prior
        print('verified',put(dest(a)/'verified.json',dict(origin=original,job=job,file=sha(folder/'seal.json'),
                  seconds=time.monotonic()-t,unique=len(codes),actions=sum(z['steps']for v in report.values()for z in v.values()))))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
