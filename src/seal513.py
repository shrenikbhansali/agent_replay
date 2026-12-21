"""Study 513. Validate every generated token, training step, eviction and retained set before grading."""
from fixed513 import (ROOT,STUDY,Path,tok,os,sys,sha,hx,put,load,NS,MODELS,TASKS,ORDERS,board,CAPS,
    corpus,check,previous,learner,collections,json,OUT,NAMES,pins,opts,name,schedule)
from read500 import public,PROBES
def files():return [*pins(),Path(__file__)]
def storage(trace,rows):
    by=[];shown=set();seen=set();kept=set()
    for i,x in enumerate(trace):
        new=sum((y['keys']for y in x['new']),[])
        replay=sum((y['keys']for y in x['extra']),[])
        assert len(new)==len(set(new))==200 and not seen.intersection(new)
        assert len(replay)==len(set(replay))==80*int(i>0)
        live=x['active'];prev=kept
        kept=set(live)
        if live:
            assert set(replay)==prev and len(kept)==len(live)==80 and kept<=prev|set(new)
        else:assert set(replay)<=set(new)
        def charge(ids):
            p=sum(len(rows[k][1])for k in ids);a=sum(len(rows[k][2])for k in ids)
            return dict(n=len(ids),by_task=dict(collections.Counter(k.split(':')[0]for k in ids)),
                inp=p,out=a,token_bytes=4*(p+a))
        seen.update(new);shown.update(replay)
        by.append(dict(stage=i+1,task=x['task'],active=charge(live),used=charge(replay),current=charge(new)))
    return dict(unique=len(shown),peak=max(z['active']['token_bytes']for z in by),stages=by)
def inspect(job,tr,questions,rows):
    [f]=(ROOT/'runs').glob('fixed513_*_'+job+'/complete.json')
    d=f.parent;doc=load(f);arg=load(d/'args.json');a=opts(arg['m'],arg['v'],arg['o'])
    assert arg==vars(a) and d.name==name(a)+'_'+job and doc['job']==job
    assert doc['outputs']==sha(d/'generations.jsonl')and doc['training']==sha(d/'training.json')
    rec=load(d/'training.json')
    assert rec['panel']==sha(STUDY) and rec['trace']==sha(d/'trace.json')
    codes=load(d/'hashes.json')
    assert codes=={p.name:sha(p)for p in pins()}and all(sha(d/'code'/k)==h for k,h in codes.items())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{a.m}.json')and env['rank']==a.rank and env['seed']==a.k and env['target']=='full'
    trace=load(d/'trace.json');plan,banks=schedule(a,rows)
    assert rec['sched']==hx(plan)and banks==[z['active']for z in trace]
    assert [q['task'] for q in trace]==list(ORDERS[a.o])
    assert all(sha(d/f'stage{i+1}.safetensors')==q['weights']for i,q in enumerate(trace))
    check(rows,plan,trace,a);bound=len(tr)
    predictions=[]
    with (d/'generations.jsonl').open()as h:
        for s in range(9):
            pred={}
            for j,t in enumerate(TASKS):
                nc=0;no=0
                for key,toks in questions[t]:
                    stage,task,k,inp,ids=json.loads(next(h))
                    assert (s,t,key,len(toks))==(stage,task,k,inp)
                    assert key not in pred and 1<=len(ids)<=CAPS[t]and all(type(i)==int and 0<=i<bound for i in ids)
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
    assert len(doc['log'])==72 and bound==len(tr)
    return a,predictions,dict(source=sha(f),job=job,train=sha(d/'training.json'),stages=[s['weights']for s in trace],
        first=hx(trace[0]['new']),cost=bill,device=env['gpu'],memory=storage(trace,rows),bank=hx(banks[0]))
def place(m,o):
    assert m in MODELS and o in ORDERS
    return OUT/m/('order'+o)
def seal(m,o,*jobs):
    assert len(jobs)==len(NAMES)==len(set(jobs))
    tr=tok(m);questions=board(m,tr);pred={};bills={}
    rows=corpus(opts(m,'R',o),tr)
    for job in jobs:
        a,answers,bill=inspect(job,tr,questions,rows)
        assert (a.m,a.o)==(m,o)and a.v not in pred
        pred[a.v]=answers;bills[a.v]=bill
        print('verified',a.v,job,bill['cost'],bill['memory']['unique'],bill['memory']['peak'],flush=True)
    assert sorted(bills)==sorted(NAMES)
    assert len({hx(b['cost']['new'])for b in bills.values()})==1
    assert bills['R']['bank']==bills['B']['bank']
    assert all(b['cost']['extra']['n']==560 and b['cost']['extra']['updates']==35 for b in bills.values())
    ref=pred['R'];gap={}
    for v,records in pred.items():
        gap[v]=[sum(records[j][u][0]!=ref[j][u][0] for u in ref[j]) for j in range(3 if v in ('R','B') else 2)]
    print('stage 1 adapters',{v:bill['stages'][0][:14]for v,bill in bills.items()},'response differences',gap)
    root=place(m,o)
    print(put(root/'seal.json',dict(costs=bills,early=gap,pred=put(root/'predictions.json',pred),
        files={p.name:sha(p)for p in files()})))
def locked(m,o):
    root=place(m,o);doc=load(root/'seal.json');assert doc['files']=={p.name:sha(p)for p in files()}
    assert doc['pred']==sha(root/'predictions.json')and sorted(doc['costs'])==sorted(NAMES)
    return root,doc,load(root/'predictions.json')
if __name__=='__main__':
    os.umask(0o077);seal(*sys.argv[1:])
