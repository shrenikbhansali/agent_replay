"""Generate a full TRACE training-only development matrix without held-back answers."""
from train500 import (ROOT,OUT,STUDY,Path,tok,encode,load,public,hx,put,sha,
    TASKS,MODELS,ORDERS,os,json,sys,receipt,files as upstream,reader,opts,NS,NAMES)
from panel500 import PROBES
CAPS=dict(zip(TASKS,(12,12,320,128,12,48,48,288)))
def files():return upstream()+[Path(__file__),ROOT/'notes/500_decode_pre.md']
def name(a):return f'matrix500_{a.m}_{a.v}_{a.o}'
def board(m,tr):
    probe=public(PROBES);info=load(STUDY)['datasets']
    assert set(probe)==set(TASKS)
    rows={}
    for t in TASKS:
        block=probe[t]
        assert len(block)==64 and all(set(x)=={'id','prompt'}for x in block)
        u=encode(tr,block)
        assert hx(u)==info[t][m]['probe_key']
        rows[t]=sorted([(x['id'],p)for x,(p,n)in zip(block,u)],key=lambda v:(len(v[1]),v[0]))
    return rows
def batches(rows,limit):
    pack=[]
    for key,p in rows:
        if pack and (len(p)+limit)*(1+len(pack))>45056:yield pack;pack=[]
        pack.append((key,p))
    if pack:yield pack
def generate(r,rows,s,t,file):
    import torch
    from lmcore import now
    net=r.net.get_base_model();tr=r.tok
    n=0;k=0;clipped=0;tic=now()
    eos=tr.eos_token_id
    assert eos==net.generation_config.eos_token_id
    for batch in batches(rows,CAPS[t]):
        size=len(batch);width=len(batch[-1][1])
        ids=[];masks=[]
        for key,p in batch:
            ids.append([tr.pad_token_id]*(width-len(p))+p)
            masks.append([0]*(width-len(p))+[1]*len(p))
        out=net.generate(input_ids=torch.tensor(ids,device='cuda'),attention_mask=torch.tensor(masks,device='cuda'),
            use_cache=True,do_sample=False,num_beams=1,max_new_tokens=CAPS[t],eos_token_id=eos,
            pad_token_id=tr.pad_token_id,return_dict_in_generate=False)
        for (key,p),g in zip(batch,out[:,width:].cpu().tolist()):
            end=g.index(eos)+1 if eos in g else len(g)
            assert 1<=end<=CAPS[t]and (end==CAPS[t]or g[end-1]==eos)
            n+=1;k+=end;clipped+=int(eos not in g)
            print(json.dumps([s,t,key,len(p),g[:end]],separators=(',',':')),file=file)
    file.flush()
    return dict(stage=s,task=t,n=n,output=k,capped=clipped,wall=now()-tic)
def run(job):
    import torch
    from lmcore import now,make_run,meta
    from schoollm import loadweights
    torch.set_num_threads(3);torch.backends.cuda.enable_cudnn_sdp(False)
    start=now()
    p,a,records=receipt(job)
    d=make_run(name(a),NS(**vars(a),job=job),files());r=reader(a,d)
    prompts=board(a.m,r.tok);r.net.eval()
    dest=d/'generations.jsonl';log=[]
    with torch.inference_mode(),dest.open('x')as f:
        for s in range(9):
            if s:loadweights(r,p/f'stage{s}.safetensors')
            for t in TASKS:
                log.append(generate(r,prompts[t],s,t,f))
            print('stage',s,'tokens',sum(b['output']for b in log[-8:]),'limits',sum(b['capped']for b in log[-8:]),round(now()-start,2),flush=True)
    info=dict(job=os.environ['SLURM_JOB_ID'],input=sha(p/'complete.json'),output=sha(dest),prior=job,
      time=now()-start,memory=torch.cuda.max_memory_allocated()/2**20,log=log)
    meta(d/'complete.json',info);print('complete',info['time'],info['memory'])
def check(job,tr,questions):
    [f]=(ROOT/'runs').glob('matrix500_*_'+job+'/complete.json')
    d=f.parent;doc=load(f)
    train=doc['prior']
    p,a,trace=receipt(train,tr)
    assert doc['job']==job and sha(p/'complete.json')==doc['input']and doc['output']==sha(d/'generations.jsonl')
    assert d.name==name(a)+'_'+job and dict(vars(a),job=train)==load(d/'args.json')
    pins=load(d/'hashes.json');assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/x)==h for x,h in pins.items())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{a.m}.json')and env['rank']==a.rank and env['seed']==a.k and env['target']=='full'
    predictions=[]
    with (d/'generations.jsonl').open()as h:
        for s in range(9):
            pred={}
            for j,t in enumerate(TASKS):
                nc=0;no=0
                for key,toks in questions[t]:
                    stage,task,k,inp,ids=json.loads(next(h))
                    assert (s,t,key,len(toks))==(stage,task,k,inp)
                    assert key not in pred and 1<=len(ids)<=CAPS[t]and all(type(i)==int and 0<=i<len(tr)for i in ids)
                    eos=tr.eos_token_id
                    stop=ids[-1]==eos;assert eos not in ids[:-1] and (stop or len(ids)==CAPS[t])
                    msg=tr.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    pred[key]=[msg,inp,len(ids),int(not stop)]
                    nc+=int(not stop);no+=len(ids)
                x=doc['log'][s*8+j]
                assert (s,t,64,nc,no)==tuple(x[v]for v in ('stage','task','n','capped','output'))
            predictions.append(pred)
        assert not h.read().strip()
    bill={k:{w:sum(item[w]for stage in trace for item in stage[k])for w in ('n','inp','out','padded')}for k in ('new','extra')}
    for k in bill:bill[k]['updates']=sum(len(stage[k])for stage in trace)
    train_env=load(p/'environment.json')
    return a,predictions,dict(source=sha(f),job=job,prior=train,train=sha(p/'complete.json'),
            stages=[s['weights']for s in trace],first=hx(trace[0]['new']),cost=bill,train_device=train_env['gpu'],eval_device=env['gpu'])
def place(m,o):
    assert m in MODELS and o in ORDERS
    return OUT/m/('order'+o)
def seal(m,o,*jobs):
    assert len(jobs)==len(NAMES)==len(set(jobs))
    tr=tok(m);questions=board(m,tr);pred={};bills={}
    for job in jobs:
        a,answers,bill=check(job,tr,questions)
        assert (a.m,a.o)==(m,o)and a.v not in pred
        pred[a.v]=answers;bills[a.v]=bill
        print('verified',a.v,job,bill['cost'])
    assert sorted(bills)==sorted(NAMES)
    assert len({hx(b['cost']['new'])for b in bills.values()})==1
    assert bills['C10']['cost']['extra']['updates']==bills['E10']['cost']['extra']['updates']
    assert all(bills[v]['cost']['extra']['n']==n for v,n in zip(NAMES,(0,56,560,560)))
    ref=pred['S'];gap={}
    for v,records in pred.items():
        gap[v]=[sum(records[j][u][0]!=ref[j][u][0] for u in ref[j]) for j in range(2)]
    print('stage 1 adapters',{v:bill['stages'][0][:14]for v,bill in bills.items()},'response differences',gap)
    root=place(m,o)
    print(put(root/'seal.json',dict(costs=bills,early=gap,pred=put(root/'predictions.json',pred),
        files={p.name:sha(p)for p in files()})))
def locked(m,o):
    root=place(m,o);doc=load(root/'seal.json');assert doc['files']=={p.name:sha(p)for p in files()}
    assert doc['pred']==sha(root/'predictions.json')and sorted(doc['costs'])==sorted(NAMES)
    return root,doc,load(root/'predictions.json')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='seal':seal(*sys.argv[2:])
    else:run(*sys.argv[1:])
