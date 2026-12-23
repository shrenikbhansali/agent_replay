"""Evaluate the paired Spider students with frozen proposals from five additional models."""
import os,sys,sqlite3
from pathlib import Path
from bxproof import ROOT,load,sha,freeze
import forecast1205 as f
from forecast1205 import p,OUT,CORPORA,MODELS,PAST
from propose1205 import a,l,hx,adapter_digest
import sqlswap1200 as w
def sources(model):
    assert model in f.RECIPIENTS
    return {**w.pins(model),**f.sources(),**{str(path.relative_to(ROOT)):sha(path)for path in
         [Path(__file__),Path(w.__file__),f.CHECK,f.ADVICE,f.TABLE,p.p.z.INDEX,p.p.z.PUBLIC]}}
def parent(model,seed,side,dose):
    old=load(PAST)
    prior=[]
    for corpus in CORPORA:
        record,=[r for r in old['corpora'][corpus]['runs'].values() if
                 r['args']==[model,str(seed),side,str(dose),'cue']]
        prior.append((record['inputs'],record['state'],record['budget'],record['device']))
    assert prior[0]==prior[1]
    return prior[0]
def proposals(corpus):
    assert corpus in CORPORA
    proof=load(f.CHECK)
    assert proof['receipt']==sha(f.TABLE)and proof['digest']==sha(f.ADVICE)
    bank=load(f.ADVICE)
    assert set(bank)==set(MODELS)
    return {m:z[corpus]for m,z in bank.items()}
def batches(corpus,tk):
    catalog,goals=p.inputs(corpus)
    advice=proposals(corpus)
    for m in MODELS:
        prompts=[a.prompt(catalog,q,text)for q,text in zip(goals,advice[m],strict=True)]
        ids=l.inputs(tk,prompts)
        assert max(map(len,ids))+a.CAP<=4096
        yield corpus+'_'+m,goals,ids
def test(model):
    assert model in f.RECIPIENTS
    a.setup(model)
    tk=l.c.get_tokenizer(model)
    for corpus in CORPORA:
        for name,goals,ids in batches(corpus,tk):
            print(name,model,len(goals),max(map(len,ids)),sum(map(len,ids)),flush=True)
def run(args,job,check):
    corpus,m,k,side,n=args
    assert m in f.RECIPIENTS and corpus in CORPORA and k=='119301'
    assert side in ('L','R')and n in ('0','298')
    seed=int(k);dose=int(n)
    if not check:w.strict.setup('strict')
    a.setup(m);lock=sources(m);node=OUT/job
    previous,expected,budget,device=parent(m,seed,side,dose)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['pins']==lock and prev['job']==job
        assert all(sha(node/f)==v for f,v in prev['digests'].items())
        tk=l.c.get_tokenizer(m);r=None;state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(m,seed,node);tk=r.tok;r.budget=budget
        state=dict(before=adapter_digest(r))
    meta=load(node/'environment.json')
    assert meta['model']==m and meta['seed']==seed and meta['base']==load(ROOT/'env'/(m+'.json'))
    assert meta['device']==device and state['before']==expected['before']
    xs,ds=w.training(tk,w.b.resources(),seed,side,dose,'cue')
    assert ds==previous
    if check:bill=load(node/'bill.json')
    else:
        bill=l.train(r,xs)
        w.put(node/'bill.json',bill)
        state['after']=adapter_digest(r)
    l.checkbill(bill,xs)
    assert bill['lr']==.0001 and state==expected
    print('matching weights',m,side,n,state,flush=True)
    metrics={};decoded={};files=['environment.json','bill.json']
    for name,goals,ids in batches(corpus,tk):
        texts,metrics[name]=a.generate(node,name,tk,ids,r)
        decoded[name]=(corpus,goals,texts)
        if not check:assert state['after']==adapter_digest(r)
        files.append(name+'.jsonl.gz')
    assert sources(m)==lock
    info=dict(job=job,args=args,device=device,state=state,training=ds,budget=budget,
              metrics=metrics,pins=lock,digests={k:sha(node/k)for k in files})
    if check:p.prove(node,info,decoded)
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(sys.argv[2])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
