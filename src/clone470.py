"""Counterfactual weight updates and public three-call procedures. No outcome feedback."""
from warm470 import ROOT,DOC,BANK,read,write,load,sha,prior,get,files as warmfiles,SEEDS,adjust,TYPES,tokenize,save,check
from board470 import hint,operation,WRITES,h
from types import SimpleNamespace as NS
from pathlib import Path
from draftcheck import parse
import json,os,sys,itertools
def files():
    return warmfiles()+[Path(__file__)]+[ROOT/'src'/(n+'.py')for n in ('sample461','schema461','draftcheck')]
def params(k,priorjob,j):
    k,j=int(k),int(j)
    assert k in SEEDS and priorjob.isdigit()and 0<=j<3
    return NS(k=k,prior=priorjob,j=j,labels=list(TYPES[4*j:4*j+4]),peak=5e-5,batch=48,budget=24576,limit=160)
def name(a):return f'clone470_{a.k}_{a.j}'
def schedule(a,doc,b,f):
    assert f in 'FR'
    key=str(a.k)+'|'+b+'|'
    order=sorted(doc['common'],key=lambda u:h(key+'rep|'+u))[:32]
    train=doc['bundles'][b]['sets'][f]
    assert len(set(train+order))==48
    indices=[]
    for s in range(2):
        ix=sorted(range(16),key=lambda u:h(key+'new|'+str(s)+'|'+str(u)))
        for j in range(4):
            l=16+16*s+j*4
            indices.append(ix[j*4:j*4+4]+list(range(l,l+4)))
    return train+order,indices
def update(r,data,order,peak):
    # The caller resets optimizer state *before* copying the same acquired adapter into each branch.
    import torch
    from schoollm import stepsizes,supervise
    assert not r.opt.state
    r.net.train();log=[]
    for j,batch in enumerate(order):
        rows=[data[i]for i in batch]
        rate=adjust(j,len(order),peak)
        for group in r.opt.param_groups:group['lr']=rate
        r.opt.zero_grad(set_to_none=True)
        n=sum(len(row[2])for row in rows);real=sum(len(row[1])for row in rows)
        avg=0;used=0
        for z in stepsizes(rows):
            loss,k=supervise(r,z);used+=k
            (loss/n).backward()
            avg+=loss.detach()
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        log.append(dict(loss=float(avg/n),input=real,output=n,padded=used,grad=grad,lr=rate))
    r.opt.zero_grad(set_to_none=True)
    return log
def item(m,u):return m+'|'+u
def queries(a,b,p,slot):
    req=[(item(m,u),p['tasks'][u]['prompts'][m])for m in WRITES for u in p['ids']]
    streams=({item(m,u):f'470|{a.k}|{b}|{u}|{slot}' for m in WRITES for u in p['ids']}if slot else None)
    assert len(req)==len(set(v for v,x in req))==120
    return req,streams
def extras(a,b,p,first):
    prompts=[];streams={};links={};known={}
    for m,u in itertools.product(WRITES,p['ids']):
        req=p['tasks'][u];t=item(m,u)
        ops=operation(first[t])
        for v in WRITES:
            rule=req['fired'][v]
            if not rule or rule['op']in ops:continue
            q=hint(req['prompts'][m],rule)
            if (t,q) not in known:
                identifier=v+'|'+t
                prompts.append((identifier,q))
                streams[identifier]=f'470|{a.k}|{b}|{u}|2'
                known[t,q]=identifier
            links[v+'|'+t]=known[t,q]
    return prompts,streams,links
def run(*argv):
    import torch
    from sample461 import unit,decode
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    from schoollm import loadweights
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    unit()
    a=params(*argv);t=now();doc=load();d=make_run(name(a),a,files())
    priorpath,origin=prior(a.k,a.prior,doc)
    r=get_reader('olmo7',a.k,d,lr=a.peak)
    archive={v[0]:v for v in tokenize(r.tok,get(BANK)['examples'])}
    rec=dict(job=os.environ['SLURM_JOB_ID'],prior=sha(priorpath/'complete.json'),adapter=origin['adapter'],
             inputs=sha(DOC),setup=now()-t,results={})
    for b,f in itertools.product(a.labels,WRITES):
        here=d/(b+'_'+f);here.mkdir()
        start=now()
        r.reset()
        loadweights(r,priorpath/'adapter.safetensors')
        row=dict(routes={})
        if f!='N':
            ids,steps=schedule(a,doc,b,f)
            train=update(r,[archive[u]for u in ids],steps,a.peak)
            check(steps,train,ids,doc,a.peak)
            row['update']=write(here/'train.json',dict(ids=ids,steps=steps,trace=train))
            row['adapter']=save(r,here/'adapter.safetensors')
            assert row['adapter']!=origin['adapter']
        else:row['adapter']=origin['adapter']
        row['prepare']=now()-start
        def sample(v,items,streams):
            path=here/(v+'.jsonl')
            cost=decode(r,items,path,None,None,streams,a.batch,a.budget,a.limit)
            row['routes'][v]=dict(output=sha(path),cost=cost)
            return path
        p=doc['bundles'][b]
        for j in range(3):
            path=sample(str(j),*queries(a,b,p,j))
            if not j:first={q['uid']:parse(q['response'],q['eos'])[0]for q in map(json.loads,path.open())}
        req,streams,links=extras(a,b,p,first)
        if req:sample('review',req,streams)
        row.update(links=links,elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20)
        rec['results'][here.name]=row
        print('placement',b,f,len(req),row['elapsed'],row['peak'],now()-t,flush=True)
    rec['wall']=now()-t
    meta(d/'complete.json',rec)
    print('ready',rec['wall'])
if __name__=='__main__':run(*sys.argv[1:])
