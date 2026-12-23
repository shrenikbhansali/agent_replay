"""Two successful targets per question in a single optimizer step, Spider to BIRD."""
import os,sys,sqlite3
from pathlib import Path
import sqlbird1201 as bird
import reader1205 as unseen
from sqlswap1200 import ROOT,hx,sha,load,freeze,put,adapter_digest,b,l,a
from sqlbird1201 import w
from reader1205 import p
PLAN=ROOT/'notes/1208_pre.md'
OUT=ROOT/'results/program/1208'
DOSES=(0,1,8,32,128,298,595)
MODES=('both','one','none','base')
MODELS=('o37','qwen3','phi14')
VIEWS=('none','o37','qwen3','gemma412')
CORPORA=p.CORPORA
def args_for(args):
    m,k,mode,dose=args
    assert m in MODELS and k in ('1','2','3')and mode in MODES and int(dose)in DOSES
    if mode=='base':assert (k,dose)==('1','0')
    if mode=='none':assert dose in ('0','595')
    return m,119300+int(k),mode,int(dose)
def pins(m):
    files=(Path(__file__),PLAN,Path(bird.__file__),Path(unseen.__file__),Path(p.__file__),
           Path(unseen.f.__file__),unseen.f.ADVICE,unseen.f.CHECK,unseen.f.TABLE)
    return {**bird.pins(m),**{str(v.relative_to(ROOT)):sha(v)for v in files}}
def training(tk,data,seed,mode,dose):
    if mode=='base':return [],None
    assert mode in MODES and dose in DOSES
    ids,selector,rank,_=w.condition(data,seed)
    catalog,pool,_,advice,lessons=data
    exchanges=set(k for k in rank if rank[k]<dose)
    assert len(exchanges)==dose
    raw=[];drafts=[];visible=[];matches=[]
    for key in ids:
        options=[advice[w.MODELS[selector[key]^j]][key]for j in (0,1)]
        assert all(s and s!='[no complete query]'for s in options)
        for j,proposal in enumerate(options):
            show=mode=='both'or(mode=='one'and j==0)
            target=options[j^int(key in exchanges)]
            text=a.prompt(catalog,pool[key],proposal if show else None)
            drafts.append(proposal);visible.append(show);matches.append(show and proposal==target)
            raw.append((str(j)+'/'+key,text,target,1.))
    assert sum(visible)==dict(both=1536,one=768,none=0)[mode]
    assert sum(matches)==(768-dose)*dict(both=2,one=1,none=0)[mode]
    steps=[raw[i:i+8]for i in range(0,len(raw),8)]
    xs=l.tokenize(tk,steps)
    stat=l.summarize(xs)
    assert stat['n']==stat['mass']==1536 and stat['steps']==192
    flat=[q for row in xs for q in row]
    for i,((name,x,y,mass),record)in enumerate(zip(flat,raw,strict=True)):
        assert name==record[0]and name[2:]==ids[i//2]and name[0]==str(i%2)
        assert y[-1]==tk.eos_token_id and mass==1
        assert l.c.decoded(tk,x+y[:-1]).endswith(record[2])
        assert record[2]==drafts[i^int(name[2:]in exchanges)]
    targets=[];prompts=[]
    for row in xs:
        prompts.append([(key,x)for key,x,y,mass in row])
        pairs=[]
        for i in range(0,8,2):
            k,x,y,_=row[i];t,z,q,_=row[i+1]
            assert k[2:]==t[2:]
            assert (x==z)==(mode=='none'or(mode=='both'and k[2:]not in rank))
            assert (y!=q)==(k[2:]in rank)
            pairs.append((k[2:],sorted([y,q])))
        targets.append(pairs)
    record=dict(stats=stat,order=hx(ids),targets=hx(targets),prompts=hx(prompts),instructions=hx(drafts),
                n_swaps=len(exchanges),selection=hx(sorted(exchanges)),shown=sum(visible),copies=sum(matches),
                history=hx(xs),long=sum(len(y)>a.CAP for k,x,y,mass in flat),max_answer=max(len(y)for k,x,y,mass in flat))
    return xs,record
def messages(corpus,data):
    cat,goals=p.inputs(corpus)
    if corpus=='spider':
        assert goals==data[2]
        adv=data[3]
    else:
        stamp=load(bird.OUT/'verified.json');assert stamp['receipt']==sha(bird.p.MANIFEST)
        adv=load(bird.p.ADVICE);assert sha(bird.p.ADVICE)==load(bird.p.MANIFEST)['sha']
    extra=unseen.proposals(corpus)['gemma412']
    assert len(extra)==len(goals)
    proposals={m:[adv[m][x['id']]for x in goals]for m in w.MODELS}
    proposals['gemma412']=extra
    return cat,goals,proposals
def batches(tk,data):
    for corpus in CORPORA:
        cat,goals,adv=messages(corpus,data)
        for view in VIEWS:
            messages0=[a.prompt(cat,g,adv[view][i]if view!='none'else None)for i,g in enumerate(goals)]
            ids=l.inputs(tk,messages0)
            assert len(ids)==len(goals)and max(map(len,ids))+a.CAP<=4096
            yield corpus+'_'+view,corpus,goals,ids
def preflight(model):
    assert model in MODELS
    a.setup(model);tk=l.c.get_tokenizer(model);data=b.resources();basic={};common=None
    for mode in MODES[:-1]:
        for dose in ((0,1,298,595)if mode!='none'else(0,595)):
            rows,rec=training(tk,data,119301,mode,dose)
            keys={k:rec[k]for k in ('targets','order','instructions')}
            if common is None:common=keys
            assert keys==common
            fixed={k:rec[k]for k in ('stats','targets','order','prompts','instructions','shown','max_answer','long')}
            assert fixed==basic.setdefault(mode,fixed)
            print(model,mode,dose,rec['copies'],rec['stats'],flush=True)
    for name,corpus,goals,ids in batches(tk,data):
        print(name,len(ids),max(map(len,ids)),flush=True)
    print('passed',model,hx(pins(model)),flush=True)
def run(args,job,check):
    model,seed,mode,dose=args_for(args)
    if not check:w.strict.setup('strict')
    a.setup(model)
    node=OUT/job;lock=pins(model)
    budget={'o37':5120,'qwen3':4096,'phi14':3072}[model]
    if check:
        prior=load(node/'complete.json')
        assert prior['job']==job and prior['pins']==lock and prior['args']==args
        assert all(sha(node/q)==v for q,v in prior['digests'].items())
        r=None;tk=l.c.get_tokenizer(model);state=prior['state']
    else:
        node.mkdir(parents=True)
        r=l.init(model,seed,node);r.budget=budget;tk=r.tok
        state={'before':adapter_digest(r)}
    meta=load(node/'environment.json')
    assert meta['base']==load(ROOT/'env'/(model+'.json'))and meta['model']==model and meta['seed']==seed
    assert 'H200'in meta['device']
    data=b.resources()
    xs,ds=training(tk,data,seed,mode,dose)
    files=['environment.json']
    if check:assert prior['training']==ds
    if xs:
        if check:bill=load(node/'bill.json')
        else:
            print('practice',args,ds,flush=True)
            bill=l.train(r,xs);state['after']=adapter_digest(r)
            put(node/'bill.json',bill)
        assert state['before']!=state['after']and bill['lr']==.0001
        l.checkbill(bill,xs);files.append('bill.json')
    else:
        assert mode=='base'
        if not check:state['after']=adapter_digest(r)
        assert state['before']==state['after']
    print('weights',args,state,flush=True)
    tests={};decoded={}
    for name,corpus,goals,seqs in batches(tk,data):
        texts,tests[name]=a.generate(node,name,tk,seqs,r)
        if not check:assert state['after']==adapter_digest(r)
        files.append(name+'.jsonl.gz')
        decoded[name]=(corpus,goals,texts)
    assert pins(model)==lock
    info=dict(job=job,args=args,training=ds,state=state,pins=lock,metrics=tests,budget=budget,
              device=meta['device'],digests={q:sha(node/q)for q in files})
    if check:p.prove(node,info,decoded)
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':preflight(sys.argv[2])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
