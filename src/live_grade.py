"""Independent reconstruction and evaluation of 286. This is the only consumer of dev labels."""
from types import SimpleNamespace
import numpy as np,argparse,time
from live_data import (AREACODES,boards,blocks,PassBit,markers,pack,unpack,codes,label,files,
            original,sha,read,approved,start,scores,ROOT,OUT,references)
from live_policy import Archive,restore,Issued,rulebook
from archive_graph import score,summarize,checks
from api_report import save
from api_bank import completed,verify
def replay(a):
    d=completed(label(a))
    args=SimpleNamespace(**read(d/'args.json'))
    meta=read(d/'done.json')
    assert label(a)==label(args)==meta['name'] and args.lr==3.e-5
    hh=verify(d,['lmcore.py']+[f.name for f in codes()if f.suffix=='.py'])
    assert all(hh[f.name]==sha(d/'code'/f.name)==sha(f)for f in codes())
    assert meta['files']=={f.name:sha(f)for f in files(a)}
    area=AREACODES[a.area]
    stream=boards(area,'stream');dev=boards(area,'dev');bs={**stream,**dev}
    assert len(stream)+len(dev)==len(bs)and len(meta['stages'])==4
    metric=PassBit(area,stream)
    stages=blocks(stream)
    cache=scores(a.model,area)
    prior={u:cache[s,u]for s,u in cache}
    book={u:rulebook(b,area)for u,b in bs.items()}
    plans={};archive={};issued=None;allinfo=[];before=[];alltrials=[];service=[];history=[]
    def get(name,s):
        x=d/f'{name}.npy'
        assert sha(x)==s,(d,name)
        return np.load(x)
    cpu=a.practice=='off'
    computed=0;logical=0
    for idx,group in enumerate(stages):
        p=d/f'stage{idx}.json';assert sha(p)==meta['stages'][idx]
        data=read(p)
        assert data['prior']==list(plans)and data['order']==list(group)
        source=get(f'public{idx}',data['public'])
        logical+=len(source)
        if not cpu and idx:computed+=len(source)
        current=unpack(bs,group,source,full=idx==0)
        if cpu or idx==0:assert np.array_equal(pack(bs,group,prior,full=idx==0),source)
        ready=start(area,group,current)if idx==0 else issued.scores(bs,book,group,current)
        given=get(f'decisions{idx}',data['decisions'])
        test=pack(bs,group,ready)
        if not np.allclose(given,test,atol=1e-10,rtol=1e-11):
            from live_data import locate
            coords=list(locate(bs,group))
            dif=abs(test-given);k=int(np.argmax(dif))
            print('replay mismatch',idx,k,coords[k],float(max(dif)),int(sum(dif>1e-8)),np.__version__,flush=True)
            raise AssertionError('replay mismatch')
        log=metric.batch(group,ready)
        path=d/f'feedback{idx}.json'
        assert sha(path)==data['log']and log==read(path)
        status=markers(log);assert status==data['service']
        service.extend(dict(stage=idx,uid=u,passed=int(bool(r and r[-1]['passed'])),first=int(bool(r and r[0]['passed'])),checks=len(r))for u,r in log.items())
        good=approved(log)
        plans.update(good);archive.update({u:current[u]for u in good})
        assert data['pool']==len(plans)==len(archive)
        w=d/f'plan{idx}.json'
        assert sha(w)==data['plan']
        tr=read(w)
        assert len(tr['batches'])==(0 if cpu else 24)
        # Revalidate every selected contrast against the accepted graph and its pre-update logits.
        used=set()
        count=0
        from agent_signals import problem
        pp={s:problem(bs,plans,s)for s in ('node','typed_tree')}
        for j,b in enumerate(tr['batches']):
            assert b['mode']==('typed_tree'if j%2 else'node')
            pr=pp[b['mode']]
            assert len(b['pairs'])==len(b['params'])==len(b['idx'])==16
            for ix,entry,params in zip(b['idx'],b['pairs'],b['params']):
                u,i,v=pr.pairs[ix]
                assert [u,list(i),list(v)]==entry
                assert np.isclose(archive[u][v]-archive[u][i],params[0],rtol=1.e-10,atol=1.e-10)
                used.add(u);count+=1
        fresh=get(f'review{idx}',data['review'])
        restored=unpack(bs,plans,fresh,plans)
        if cpu:assert np.array_equal(pack(bs,plans,prior,plans),fresh)
        else:
            loss=get(f'loss{idx}',data['loss'])
            assert loss.shape==(24,2)and np.isfinite(loss).all()
            assert data['counts']['steps']==24*(idx+1)
            assert data['l2']>0. and data['readout']<.2
            if idx==3 or args.all_checkpoints:assert sha(d/f'adapter{idx}'/'adapter_model.safetensors')==data['adapter']
            computed+=len(fresh);logical+=len(fresh)
        archive=restored
        issued=restore(d,idx,data['state'])
        assert issued.keys==list(plans)and issued.policy==a.serve
        # The dense representation on disk is for exact replay. Count active coordinates and live request keys.
        st=issued.state()
        assert all(st[k]==data['state'][k]for k in st)
        history.append(issued)
        allinfo.append(dict(stage=idx,**status,pool=len(plans),fragments=st['code'],live=st['live'],coords=st['nnz'],
            lessons=count,tasks=len(used),fallback=int(sum(z['fallback']for z in tr['stats'])),l2=data.get('l2',0.),
            init=data.get('mae',0.),queries=len(source),reviews=0 if cpu else len(fresh),wall=data['wall'],**data['counts']))
        print('replayed',d.name,idx,len(plans),len(used),st['code'],flush=True)
    public=get('dev',meta['dev'])
    devraw=unpack(bs,dev,public)
    if cpu:assert np.array_equal(pack(bs,dev,prior),public)
    logical+=len(public);computed+=0 if cpu else len(public)
    assert logical==sum(c['queries']for c in meta['costs'])
    assert computed==sum(c['queries']for c in meta['costs']if not c['cached'])
    vals={**archive,**devraw}
    output=issued.scores(bs,book,dev,vals)
    assert np.allclose(pack(bs,dev,output),get('deployment',meta['deployed']),atol=1.e-10,rtol=1.e-11)
    report=dict(job=d.name.split('_')[-1],logical=logical,computed=computed,wall=meta['wall'],peak=meta['peak'],
          total=len(plans),cost=sum(z['checks']for z in service),hits=sum(z['first']for z in service),**meta['counts'])
    return SimpleNamespace(path=d,stream=stream,bs=bs,dev=dev,book=book,vals=vals,prior=prior,plans=plans,
         stages=allinfo,history=history,report=report,output=output,issued=issued,service=service)
def digest(a):return 'result_'+label(a)
def evaluate(a,scope='main'):
    t0=time.monotonic()
    v=replay(a)
    bs,book,plans,dev,vals=v.bs,v.book,v.plans,v.dev,v.vals
    y=references(AREACODES[a.area],'dev',dev)
    labels=checks(dev,y)
    prefix=digest(a)
    logs=[];summary=[]
    fixed=dict(model=a.model,area=a.area,practice=a.practice,serve=a.serve,seed=a.seed,tag=a.tag)
    def record(arm,policy):
        base=dict(**fixed,arm=arm)
        yy=score(dev,y,policy)
        logs.extend(dict(**base,**lab,**row)for lab,row in zip(labels,yy))
        sm=summarize(yy)
        summary.append(dict(**base,**sm))
        if arm in ('issued','weights','memory','program','both','independent','prior','zero'):
            print(prefix,arm,*[round(sm[k],4)for k in ('joint','first','nodes','path','jointtree','solved')],
                       round(time.monotonic()-t0,1),flush=True)
    record('issued',v.output)
    record('weights',vals)
    record('prior',v.prior)
    record('drop_program',v.issued.scores(bs,book,dev,vals,program=False))
    record('drop_memory',v.issued.scores(bs,book,dev,vals,memory=False))
    shuffle=np.random.default_rng(286).permutation(len(plans))
    record('shuffle',v.issued.scores(bs,book,dev,vals,permutation=shuffle))
    record('earliest',v.history[0].scores(bs,book,dev,vals))
    z={u:np.zeros_like(vals[u])for u in vals}
    record('drop_weight',v.issued.scores(bs,book,dev,z))
    fit=Archive(bs,book,plans).refresh(vals)
    for name in dict.fromkeys([a.serve,'both','independent','program','memory','dense','plus','id','light']):
        state=fit.issue(name)
        deploy=state.scores(bs,book,dev,vals)
        if name==a.serve:
            # Solver reductions can vary by BLAS implementation. Rebuild outputs from the saved policy as primary.
            delta=np.abs(pack(bs,dev,deploy)-pack(bs,dev,v.output))
            assert max(delta)<.005,(float(max(delta)),name)
            v.report['refit_diff']=float(max(delta))
        record(name,deploy)
    for name,source in [('zero',z),('initial',v.prior)]:
        fit.refresh(source)
        choices=['both','independent']if scope=='main'else ['both','independent','memory','program','plus','dense']
        for serve in choices:
            s=fit.issue(serve)
            record(name if serve=='both'else name+'_'+serve,s.scores(bs,book,dev,source))
    for suffix,rows in [('summary',summary),('cases',logs),('stages',v.stages),('service',v.service),('verified',[v.report])]:
        save(OUT/f'{prefix}_{suffix}.csv',rows)
    print('validated',prefix,len(logs),round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('sizes')
    p.add_argument('areas')
    p.add_argument('practice',nargs='+')
    p.add_argument('--serve',default='both')
    p.add_argument('--tag',default='a')
    p.add_argument('--seed',type=int,default=286)
    p.add_argument('--scope',default='main')
    args=p.parse_args()
    for m in args.sizes:
        for a in args.areas:
            for v in args.practice:evaluate(SimpleNamespace(model='olmo'+m,area=a,practice=v,serve=args.serve,tag=args.tag,seed=args.seed),args.scope)
