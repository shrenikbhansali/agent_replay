"""305. Replay calls, reconstruct rewards and verify the learned code and curriculum before grading."""
from teach_numpy import select
if __name__=='__main__':select()
import time,argparse,numpy as np
from types import SimpleNamespace
from port_live import (Scores,ROOT,OUT,AREACODES,sha,read,files,pack,unpack,State,Meta,boards,blocks,
        PassBit,original,prior,start,approved,markers,rulebook,serve,terms,MODES)
from teach_state import label,choose,refresh,exposure,ingredients,validate_draws
from live_data import scores,references,locate
from api_bank import completed,verify
from api_report import save
from score_cert import squash,predict,correct
from mask_agent import profile
from archive_graph import score,summarize,checks
def verify_asset(d,meta,name,fn=read):
    path=d/name
    assert sha(path)==meta,(d,name)
    return fn(path)
def sequence(d,records,idx):
    ordered=[]
    for prefix in ('pre','post'):
        item=records[prefix]
        phases=verify_asset(d,item['lookup'],prefix+str(idx)+'.json')
        raw=verify_asset(d,item['returns'],prefix+str(idx)+'.npy',np.load)
        assert raw.ndim==1 and item['n']==len(raw)
        c=0
        for st in phases:
            keys=[(u,(i,j))for u,i,j in st['keys']]
            ordered.append((st['name'],keys,raw[c:c+len(keys)]))
            c+=len(keys)
        assert c==len(raw)and np.isfinite(raw).all()
    return ordered
def delta(a,b,book,plan):
    assert a.plan.keys==b.plan.keys==list(plan)
    assert a.laws==b.laws and a.amplitude==b.amplitude
    E=np.max(np.abs(a.plan.records-b.plan.records))
    D=max(np.max(abs(book[k].emit(a.plan.program)-book[k].emit(b.plan.program)))for k in plan)
    assert max(E,D)<.006,(E,D)
    return max(E,D)
def replay(x):
    name=label(x);d=completed(name)
    q=SimpleNamespace(**read(d/'args.json'))
    assert label(q)==name
    ledger=read(d/'done.json')
    hh=verify(d,['lmcore.py']+[p.name for p in ingredients()if p.suffix=='.py'])
    assert all(sha(p)==sha(d/'code'/p.name)==hh[p.name]for p in ingredients())
    assert ledger['name']==name and {p.name:sha(p)for p in files(q)}==ledger['files']
    assert ledger['readout']<.2
    tic=time.monotonic()
    area=AREACODES[q.area]
    stream=boards(area,'stream');parts=blocks(stream)
    prior0=original('olmo'+q.size,q.area,parts[0])
    assert np.array_equal(verify_asset(d,ledger['boot'],'boot.npy',np.load),pack(stream,parts[0],prior0,full=True))
    cpu=q.policy=='off'
    fixed=scores('olmo'+q.size,area)if cpu else None
    service=PassBit(area,stream)
    todo=[];book={};archive={};stages=[];live=[];history=[];cal=[]
    steps=0;probes=len(prior(prior0));all_charge=[]
    def issue(keys,reason):
        why,req,rows=todo.pop(0)
        assert reason==why and keys==req,(reason,why,len(keys),len(req))
        if cpu:assert np.array_equal(rows,np.array([fixed['stream',u][ij]for u,ij in keys]))
        return rows
    cache=Scores(issue,prior(prior0))
    for idx,group in enumerate(parts):
        L=verify_asset(d,ledger['stages'][idx],f'stage{idx}.json')
        assert list(archive)==L['before']and list(group)==L['order']
        todo=sequence(d,L,idx)
        assert [(v['reason'],v['n'])for v in L['charges']]==[(r,len(v))for r,_,v in todo]
        all_charge.extend(L['charges'])
        book.update({u:rulebook(b,area)for u,b in group.items()})
        if idx==0:issued=start(area,group,prior0)
        else:
            cheap,width=history[-1].emit(stream,book,group)
            issued=serve(group,cheap,width,cal,cache,dense=q.dense)
        old=verify_asset(d,L['pred'],f'pred{idx}.npy',np.load)
        assert np.allclose(pack(stream,group,issued),old,atol=1.e-10,rtol=1.e-10)
        log=service.batch(group,issued)
        assert verify_asset(d,L['feedback'],f'feedback{idx}.json')==log
        new=approved(log);archive.update(new)
        assert len(archive)==L['archive']
        assert all(L['service'][k]==n for k,n in markers(log).items())
        live.extend(dict(idx=idx,uid=k,passed=int(k in new),first=int(bool(rec and rec[0]['passed'])),checks=len(rec))
             for k,rec in log.items())
        fit=Meta(stream,book,archive)
        pre=refresh(q,fit,cache)
        assert not any(z[0].startswith('service')for z in todo)
        assert sum(len(r['keys'])for r in cache.log)==L['pre']['n']
        cache.log=[]
        before=State.load(d,'teach'+str(idx),L['teacher'])
        err=delta(before,pre.state,book,archive)
        assert np.allclose(pre.cal,L['pre_cal'],rtol=1.e-10)
        plan=verify_asset(d,L['tickets'],f'lesson{idx}.json')
        recompute=choose(q,fit,pre,idx)
        validate_draws(q,idx,plan,recompute)
        assert plan['batches']==recompute['batches'],(name,idx,'sample')
        assert all(plan['selectors'][k]['used']==recompute['selectors'][k]['used']for k in MODES)
        trace=verify_asset(d,L['updates'],f'train{idx}.npy',np.load)
        assert trace.shape==(len(plan['batches']),2)and np.isfinite(trace).all()
        if len(trace):
            assert np.mean(trace[:,1]>0)>.8
            steps+=len(trace)
            cache=Scores(issue)
        if L['adapter']is not None:assert sha(d/f'adapter{idx}'/'adapter_model.safetensors')==L['adapter']
        assert steps==L['counts']['steps']
        if len(trace)or exposure(q)!=exposure(q,True):now=refresh(q,fit,cache,True)
        else:now=pre
        assert not todo and sum(len(r['keys'])for r in cache.log)==L['post']['n']
        cache.log=[]
        after=State.load(d,idx,L['public'])
        err=max(err,delta(after,now.state,book,archive))
        assert np.allclose(L['cal'],now.cal,rtol=1.e-10)
        history.append(after);cal=L['cal']
        keys=set();rows=set()
        for b in plan['batches']:
            h=fit.channels[b['mode']].f
            for ix,(u,i,j)in zip(b['index'],b['pairs']):
                assert h.p.pairs[ix]==(u,tuple(i),tuple(j))
                rows.add(u);keys.add((u,tuple(i)));keys.add((u,tuple(j)))
        probes+=L['pre']['n']+L['post']['n']
        eligible=sum(k.f.sz for k in fit.channels.values())
        y=L['public']['plan']
        qstats=[v.stats for v in pre.models.values()]
        stages.append(dict(idx=idx,**L['service'],pool=len(archive),fitting=L['pre']['n']-L['service']['actions'],
            review=L['post']['n'],eligible=eligible,l2err=err,batches=len(trace),ncal=q.cal,
            tasks=len(rows),prompts=len(keys),operator=y['code'],examples=y['live'],active=sum(r['nonzero']for r in qstats),
            newly=sum(r['isolated']for r in qstats),native=sum(r['native']for r in qstats),mass=sum(r['mass']for r in qstats),
            fallback=sum(s['used']=='uniform'for s in plan['selectors'].values()),wall=L['wall'],**L['counts']))
        print('replayed',name,idx,len(archive),round(err,6),steps,len(rows),len(keys),round(time.monotonic()-tic,2),flush=True)
    dev=boards(area,'dev');bs={**stream,**dev}
    assert len(dev)+len(stream)==len(bs)
    val=verify_asset(d,ledger['dev'],'dev.npy',np.load)
    raw=unpack(dev,dev,val)
    if cpu:assert np.array_equal(val,pack(dev,dev,{u:fixed['dev',u]for u in dev}))
    assert all_charge==ledger['costs'][1:-1]and ledger['costs'][0]['n']==len(prior(prior0))
    assert ledger['costs'][-1]['n']==len(val)
    assert probes+len(val)==sum(r['n']for r in ledger['costs'])
    book.update({u:rulebook(b,area)for u,b in dev.items()})
    cheap,width=history[-1].emit(bs,book,dev)
    t={u:width[u]*squash(z,cal,1.)for u,z in raw.items()}
    output={u:cheap[u]+t[u]for u in dev}
    target=verify_asset(d,ledger['deployed'],'deployment.npy',np.load)
    assert np.allclose(pack(dev,dev,output),target,atol=1.e-10,rtol=1.e-10)
    report=dict(job=d.name.split('_')[-1],requests=len(stream),pool=len(archive),wall=ledger['wall'],peak=ledger['peak'],
       probes=probes,eval_probes=len(val),initial=ledger['costs'][0]['n'],stream_tokens=sum(r['tokens']for r in all_charge),
       review=sum(x['review']for x in stages),eligible=sum(x['eligible']for x in stages),
       service=sum(x['actions']for x in stages),accepted=sum(x['passed']for x in stages),early=sum(x['first']for x in stages),
       checks=sum(x['cost']for x in stages),**ledger['counts'])
    return SimpleNamespace(q=q,name=name,path=d,stream=stream,dev=dev,bs=bs,book=book,plans=archive,values=cache.values,
        raw=raw,t=t,cheap=cheap,output=output,width=width,cal=cal,stages=stages,history=history,report=report,live=live)
def evaluate(x):
    v=replay(x)
    a=v.q;state=v.history[-1]
    fixed={('pricing' if key=='cost' else key):v for key,v in vars(a).items()}
    y=references(AREACODES[a.area],'dev',v.dev)
    labels=checks(v.dev,y)
    table=[];cases=[];cost=[]
    def assess(name,vals):
        points=score(v.dev,y,vals);r=summarize(points)
        table.append(dict(**fixed,agent=name,**r))
        cases.extend(dict(agent=name,**lab,**record)for lab,record in zip(labels,points))
        print('result',v.name,name,*[round(r[key],4)for key in ('joint','nodes','path','first','solved')],flush=True)
    def add(p):return {u:p[u]+v.t[u]for u in v.dev}
    assess('full',v.output)
    assess('model',v.raw)
    assess('bounded',v.t)
    assess('cheap',v.cheap)
    rule,_=state.emit(v.bs,v.book,v.dev,memory=False)
    assess('rules',rule)
    assess('portable',add(rule))
    mem,_=state.emit(v.bs,v.book,v.dev,program=False)
    assess('memory',mem)
    assess('model_memory',add(mem))
    perm=np.random.default_rng(299).permutation(len(v.plans))
    shuffled,_=state.emit(v.bs,v.book,v.dev,permutation=perm)
    assess('shuffle',add(shuffled))
    for u,b in v.dev.items():
        first,t,c=profile(b,v.cheap[u],v.width[u],v.t[u])
        assert (first,t)==predict(b,v.output[u])
        cost.append(dict(uid=u,task=y[u]['group'],**c))
    info=dict(**v.report,acting=sum(z['act']for z in cost),teaching=sum(z['teach']for z in cost),
              structural=sum(z['smooth']for z in cost),lazy=sum(z['full']for z in cost))
    prefix=OUT/('eval_'+v.name)
    for k,data in [('summary',table),('cases',cases),('cost',cost),('report',[info]),('stages',v.stages),('service',v.live)]:
        save(strpath(prefix,k),data)
    print('validated',v.name,info['acting'],info['teaching'],info['lazy'],flush=True)
def strpath(p,k):return p.with_name(p.name+'_'+k+'.csv')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size');p.add_argument('area');p.add_argument('policy');p.add_argument('deploy',choices=['portable','live']);p.add_argument('cost');p.add_argument('acquire')
    p.add_argument('tag');p.add_argument('--seed',type=int,default=299)
    evaluate(p.parse_args())

