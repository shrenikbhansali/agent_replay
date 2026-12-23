"""Restore the policy that generated the experience and continue from its successes."""
import sys,os,sqlite3,contextlib
from pathlib import Path
from bxproof import ROOT,load,sha,freeze,confirm,tasks
import harvest1203 as h
from harvest1203 import w,a,b,l,OUT,PLAN,ADAPTER,adapter_digest,VIEWS,hx
def parent(tag,job):
    cases=[t for t in tasks([tag],'harvest1203')if t['job']==job]
    item,=cases
    d=OUT/job
    info,record=confirm(OUT,item)
    assert item['gpu']=='h100'and item['args']==info['args']
    env,donor,arm,seed=h.parse(info['args'])
    expected=h.pins(env,donor)
    if env=='alf'and donor=='qwen3':expected.update(qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
    assert info['pins']==expected
    assert record['model']==donor and record['seed']==seed
    bank=load(d/'histories.json')
    assert bank['job']==job and bank['receipt']==info['receipt']and bank['verification']==info['verifier']
    assert h.snapshot(d)[1]==info['state']['after']
    return env,donor,arm,info,bank
def verify(args):
    tag,job,m,k,init,view,group,mode,rate=args
    assert tag.startswith('bx')and tag[2:].isdecimal()and job.isdecimal()
    assert m in ('o37','qwen3')and k in ('1','2','3')and init in ('self','fresh')
    assert group in ('common','all')and mode in ('none','cue','mix')and view in (*VIEWS,'skip')
    assert rate in ('0.0001','0.00002')
    if view=='skip':assert (k,init,group,mode,rate)==('1','self','all','none','0.0001')
    env,donor,arm,info,bank=parent(tag,job)
    if init=='self':assert m==donor
    seed={'alf':116800,'shop':119100}[env]+int(k)
    return env,donor,arm,info,bank,m,seed,init,view,group,mode,float(rate)
def pins(env,m,tag,job):
    d=OUT/job
    files=[Path(__file__),ROOT/'jobs'/(tag+'.json'),d/'checked.json',d/'histories.json',d/ADAPTER]
    return {**h.pins(env,m),**{str(path.relative_to(ROOT)):sha(path)for path in files}}
def select(env,job,bank,view,group):
    key='key'if env=='alf'else'id'
    histories={};keys={}
    for v in VIEWS:
        d=OUT/job/('wins_'+v+'.jsonl.gz')
        data=bank['archive'][v]
        assert sha(d)==data['file']
        histories[v]=x=b.b.readrows(d)
        ids=[z[key]for z in x]
        assert len(ids)==len(set(ids))==data['n']and hx(ids)==data['ids']
        keys[v]=ids
    common=set(keys['none'])&set(keys['cue'])
    assert bank['shared']==len(common)
    use=[z for z in histories[view] if group=='all'or z[key]in common]
    if group=='common':
        assert len(use)>=24 and hx([z[key]for z in use])==bank['alignment']
    return use
@contextlib.contextmanager
def provide(env,job,donor,arm,view,group,rows):
    module=a if env=='alf'else b
    original=module.select
    if env=='alf':
        def get(d,v,who,subset):
            assert (d,v,who,subset)==(donor,view,arm,group)
            return job,rows
    else:
        def get(node,d,who,v,subset):
            assert (node,d,who,v,subset)==(job,donor,arm,view,group)
            return rows
    module.select=get
    try:yield
    finally:module.select=original
def dataset(tk,env,job,donor,arm,rows,view,group,mode,seed):
    if view=='skip':return [],None
    key='key'if env=='alf'else'id'
    with provide(env,job,donor,arm,view,group,rows):
        if env=='alf':
            xs,ds=a.dataset(tk,seed,donor,view,arm,group,mode)
            n=len(rows)*8
        else:
            xs,ds=b.dataset(tk,job,donor,arm,view,group,mode,seed)
            n=len(rows)*10 if group=='common'else sum(sum(v['legal'])for v in rows)
    assert ds['games']==len(rows)and ds['stats']['n']==n and len(xs)==(n+7)//8
    return xs,dict(ds,keys=hx([z[key]for z in rows]))
def evaluate(env,node,tk,r,state):
    metrics,files=w.score(env,node,tk,r,state)
    starts=h.retain(env)
    if env=='alf':
        metrics['retain']=a.u.deploy(node,'retain',starts,'none',r,tk)
        files.append('retain.jsonl')
    else:
        target=node/'retain'
        if r is not None:target.mkdir()
        with b.w.shop()as env:
            metrics['retain']=b.b.evaluate(target,env,starts,'none',r,tk)
        assert env.summary['n']==len(starts)and env.summary['actions']==metrics['retain']['actions']
        assert env.summary.get('settled',0)==metrics['retain']['checkout']
        files.append('retain/none.jsonl.gz')
    if r is not None:assert state==adapter_digest(r)
    return metrics,files
def run(args,job,check):
    tag,source=args[:2]
    if not check:w.r97.setup('strict')
    env,donor,arm,info,bank,m,seed,init,view,group,mode,rate=verify(args)
    w.configure(env,m)
    node=OUT/job;lock=pins(env,m,tag,source)
    r,tk,state=w.init(node,m,seed,h.budget(env,m),check)
    metadata=load(node/'environment.json')
    assert metadata['seed']==seed and metadata['model']==m and metadata['base']==load(ROOT/'env'/(m+'.json'))
    if init=='self':
        expected=info['state']['after']
        if not check:
            h.restore(r,OUT/source,expected)
            state['before']=adapter_digest(r)
        assert state['before']==expected
    rows=select(env,source,bank,view,group)if view!='skip'else[]
    xs,ds=dataset(tk,env,source,donor,arm,rows,view,group,mode,seed)
    if check:
        prev=load(node/'complete.json')
        assert prev['pins']==lock and prev['training']==ds and prev['args']==args
    files=['environment.json']
    if xs:
        print('fit',args,ds,flush=True)
        files.append('bill.json')
        if check:bill=load(node/'bill.json')
        else:
            bill=l.train(r,xs,lr=rate)
            a.put(node/'bill.json',bill)
            state['after']=adapter_digest(r)
        l.checkbill(bill,xs)
        assert bill['lr']==rate and state['before']!=state['after']
    else:
        assert view=='skip'and init=='self'
        if not check:state['after']=adapter_digest(r)
        assert state['before']==state['after']
    print('weights',state,flush=True)
    metrics,traces=evaluate(env,node,tk,r,state['after'])
    assert pins(env,m,tag,source)==lock
    content=dict(job=job,args=args,env=env,seed=seed,device=metadata['device'],state=state,pins=lock,
                 budget=h.budget(env,m),training=ds,metrics=metrics,digests={f:sha(node/f)for f in files+traces})
    print(args,metrics,flush=True)
    if check:
        assert prev==content and job!=os.environ['SLURM_JOB_ID']
        freeze(node/'checked.json',dict(content,receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID']))
    else:freeze(node/'complete.json',content)
def test(env,m):
    w.configure(env,m);tk=l.c.get_tokenizer(m)
    donor='o37';arm='A';seed={'alf':116801,'shop':119101}[env]
    for group in ('common','all'):
        data,_=w.g.pair(env,donor,arm,group)
        for view in VIEWS:
            original=None
            for mode in ('none','cue','mix'):
                xs,ds=dataset(tk,env,'demo',donor,arm,data[view],view,group,mode,seed)
                if original is None:original=ds
                assert all(ds[k]==original[k]for k in ('order','labels','keys','games'))
                assert ds['stats']['out']==original['stats']['out']
                assert ds.get('clipped',0)==original.get('clipped',0)
                if group=='common'and mode=='cue':
                    control,ref=w.fit_data(tk,[env,m,str(seed),donor,arm,view,group,mode])
                    assert xs==control and all(ds[k]==v for k,v in ref.items()if k!='collector')
                print(env,m,group,view,mode,len(xs),ds['stats']['n'],ds.get('clipped'),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    elif sys.argv[1]=='test':test(*sys.argv[2:])
    else:raise ValueError(sys.argv[1])
