"""Apply the same Spider training recipe to a separate BIRD deployment with no BIRD lessons."""
import sqlite3,os,sys
from pathlib import Path
import birddraft1201 as p
from birddraft1201 import a,z,ROOT,OUT,load,sha,hx,freeze,put,l,adapter_digest
import sqlswap1200 as w
from sqlswap1200 import b,VIEWS
def pins(m):
    return {**p.pins(m),**w.pins(m),**{str(q.relative_to(ROOT)):sha(q)for q in
                 (Path(__file__),Path(w.__file__),p.MANIFEST,p.ADVICE,OUT/'verified.json')}}
def queries(tk):
    public=z.inputs();pub=public['goals'];catalog=public['catalog']
    meta=load(p.MANIFEST);check=load(OUT/'verified.json')
    assert check.pop('job')!=meta.pop('job')and check.pop('receipt')==sha(p.MANIFEST)and check==meta
    assert meta['sources']=={m:p.pins(m)for m in sorted(b.MODELS)}and meta['sha']==sha(p.ADVICE)
    adv=load(p.ADVICE)
    results={v:l.inputs(tk,[a.prompt(catalog,g,adv[v][g['id']]if v!='none'else None)for g in pub])for v in VIEWS}
    assert all(len(x)==294 for x in results.values())
    assert max(len(seq)for batch in results.values()for seq in batch)+a.CAP<=4096
    return pub,results
def run(args,job,check):
    model,seed,side,dose,mode=w.args_for(args)
    if not check:w.strict.setup('strict')
    a.setup(model);lock=pins(model)
    node=OUT/job
    budget={'qwen3':4096,'phi14':3072}.get(model,5120)
    if check:
        prev=load(node/'complete.json')
        assert prev['args']==args and prev['pins']==lock and prev['job']==job
        assert all(sha(node/k)==v for k,v in prev['digests'].items())
        tk=l.c.get_tokenizer(model);r=None;state=prev['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,seed,node);tk=r.tok;r.budget=budget
        state={'before':adapter_digest(r)}
    env=load(node/'environment.json')
    assert env['model']==model and env['base']==load(ROOT/'env'/(model+'.json'))and env['seed']==seed
    seqs,ds=w.training(tk,b.resources(),seed,side,dose,mode)
    if check:
        assert prev['training']==ds
        bill=load(node/'bill.json')
    else:
        print('fit',args,ds['counts'],ds['stats'],flush=True)
        bill=l.train(r,seqs);put(node/'bill.json',bill);state['after']=adapter_digest(r)
    assert bill['lr']==.0001 and state['before']!=state['after']
    l.checkbill(bill,seqs)
    goals,query=queries(tk);texts={};metrics={}
    for view,ids in query.items():
        texts[view],metrics[view]=a.generate(node,view,tk,ids,r)
        if not check:assert state['after']==adapter_digest(r)
    assert lock==pins(model)
    files=['environment.json','bill.json']+[v+'.jsonl.gz'for v in VIEWS]
    rec=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,device=env['device'],
             budget=budget,digests={f:sha(node/f)for f in files})
    p.proof(node,rec,goals,texts,check)
if __name__=='__main__':
    os.umask(0o077);op=sys.argv[1]
    if op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(op)
