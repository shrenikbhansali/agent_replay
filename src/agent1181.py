"""Train or load an instruction learner, generate without simulator access, then grade on CPU."""
import sqlite3,sys,os,gzip,tempfile,json,subprocess
from pathlib import Path
import apptext1181 as t
import cxlearn938 as l
from bxproof import ROOT,load,sha
from successor1168 import adapter_digest
from live1181 import summary
def setup(model):
    assert model in ('o37','qwen3')
    l.MODELS=tuple(set(l.MODELS+(model,)))
    if model=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
def preflight(model):
    setup(model)
    tok=l.c.get_tokenizer(model)
    labels=set()
    for arm in ('independent','example'):
        xs,b=t.training(tok,arm,118101);labels.add(b['labels'])
        print(arm,b,'longest',max(len(p)+len(y)for step in xs for _,p,y,_ in step),
             max(len(y)for step in xs for _,p,y,_ in step),flush=True)
        for step in xs:
            for _,p,y,_ in step:assert t.parse(tok,y)
    assert len(labels)==1
    cases=t.examples(tok,'dev')
    print('dev',model,len(cases),[max(len(x['ids'][j])for x in cases)for j in (0,1)],t.digest(t.pins(model)))
def deploy(path,cases,idx,r,tk):
    seqs=[x['ids'][idx]for x in cases]
    if r is None:
        with gzip.open(path,'rt')as f:outputs=json.load(f)
    else:
        outputs=l.c.greedy(r,seqs,bs=12,cap=t.CAP,budget=22000)
        with gzip.open(path,'xt')as f:json.dump(outputs,f,separators=(',',':'))
    programs=[]
    for x,ids in zip(cases,outputs,strict=True):
        assert all(isinstance(i,int)and 0<=i<len(tk)for i in ids)
        programs.append(dict(key=x['key'],query=x['query'],code=t.parse(tk,ids)))
    return programs,dict(n=len(cases),docs=sum(x['docs']for x in cases),inputs=t.digest(seqs),
            items=t.digest([[x[k]for k in ('key','query','neighbor','docs')]for x in cases]),
            input_tokens=sum(map(len,seqs)),output_tokens=sum(map(len,outputs)),
            capped=sum(y[-1]!=tk.eos_token_id for y in outputs),programs=t.digest(programs))
def grade(path,programs,repeat):
    with tempfile.TemporaryDirectory()as d:
        src=Path(d)/'private.json';dst=Path(d)/'grades.json'
        l.put(src,programs)
        subprocess.run(['bash','jobs/live1181.sh',str(src),str(dst)],cwd=ROOT,check=True)
        res=load(dst)
    assert res['inputs']==t.digest(programs)
    for view,data in res['report'].items():
        for cand,row in zip(programs[view],data['rows'],strict=True):
            assert row['key']==cand['key']and row['raw']==t.digest(cand['code'])
        assert summary(data['rows'])==data['metrics']
    scores=dict(res,job=path.name,receipt=sha(path/'complete.json'))
    out=path/'scores.json'
    if repeat:assert load(out)==scores
    else:l.put(out,scores)
    return sha(out)
def main(args,job,op):
    model,seed,arm=args
    seed=int(seed);assert seed==118101
    assert arm in ('base','independent','example','mix')
    setup(model);lock=t.pins(model)
    path=t.OUT/job
    verify=op in ('check','replay')
    files=['environment.json','none.json.gz','cue.json.gz']
    if verify:
        prev=load(path/'complete.json')
        assert prev['job']==job and prev['args']==args and prev['pins']==lock
        assert all(sha(path/k)==v for k,v in prev['digests'].items())
        tk=l.c.get_tokenizer(model);r=None;state=prev['state']
    else:
        path.mkdir(parents=True);r=l.init(model,seed,path);r.budget=3300;tk=r.tok
        state={'before':adapter_digest(r)}
    meta=load(path/'environment.json')
    assert meta['model']==model and meta['seed']==seed and meta['base']==load(ROOT/'env'/(model+'.json'))
    rows,ds=t.training(tk,arm,seed)
    if rows:
        files.append('bill.json')
        if verify:bill=load(path/'bill.json')
        else:
            print('fit',model,arm,ds,flush=True)
            bill=l.train(r,rows,lr=.0001)
            l.put(path/'bill.json',bill)
        l.checkbill(bill,rows)
        assert bill['lr']==.0001
    if verify:assert prev['training']==ds
    else:state['after']=adapter_digest(r)
    assert (state['before']==state['after'])==(not rows)
    cases=t.examples(tk,'dev')
    metrics={};programs={}
    for idx,view in enumerate(('none','cue')):
        programs[view],metrics[view]=deploy(path/(view+'.json.gz'),cases,idx,r,tk)
        if not verify:assert adapter_digest(r)==state['after']
        print(view,metrics[view],flush=True)
    assert t.pins(model)==lock
    rec=dict(job=job,args=args,training=ds,pins=lock,metrics=metrics,state=state,device=meta['device'],
             digests={k:sha(path/k)for k in files})
    if verify:
        verifier=os.environ['SLURM_JOB_ID'];assert prev==rec and verifier!=job
        stamp=grade(path,programs,op=='replay')
        assert t.pins(model)==lock
        if op=='check':
            l.put(path/'checked.json',dict(rec,verifier=verifier,receipt=sha(path/'complete.json')))
        else:assert load(path/'checked.json')['verifier']!=verifier
        l.put(path/(op+'.json'),dict(source=sha(path/'checked.json'),scores=stamp,verifier=verifier))
    else:l.put(path/'complete.json',rec)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1];assert op in ('preflight','run','check','replay')
    if op=='preflight':preflight(sys.argv[2])
    elif op=='run':main(sys.argv[2:],os.environ['SLURM_JOB_ID'],op)
    else:main(sys.argv[3:],sys.argv[2],op)
