"""Independent reconstruction of matched replay and every output before reading development references."""
from paired533 import *
from seal511 import FixedSize
import collections,csv,statistics
def auditpins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),ROOT/'src/seal511.py',ROOT/'src/score503.py',*paths()]}
def identify(a,job):
    d=ROOT/'runs'/(name(a)+'_'+job)
    doc=load(d/'complete.json');arg=load(d/'args.json')
    assert doc['job']==job and vars(a)==arg
    assert {p.name:sha(p)for p in paths()}==load(d/'hashes.json')
    assert all(sha(p)==sha(d/'code'/p.name)for p in paths())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{a.m}.json')and env['rank']==8 and env['seed']==10307 and env['target']=='full'
    assert ('H200'if a.m=='olmo7'else'H100')in env['gpu']
    trace=load(d/'trace.json');trn=load(d/'trained.json')
    assert trn['trace']==sha(d/'trace.json')and doc['receipt']==sha(d/'trained.json')
    assert trn['selection']==sha(MATCH)and trn['split']==sha(PANEL)
    assert doc['read']['gen']==sha(d/'decoded.jsonl')and len(doc['read']['log'])==16
    assert len(trace)==15 and all(sha(d/f'stage{i+1}.safetensors')==r['weights']for i,r in enumerate(trace))
    return d,trace,trn,doc,env
def decode(d,tr,meta,o,probes):
    n=0;records=[]
    with (d/'decoded.jsonl').open()as f:
        for s in range(16):
            stage={};cut=length=0
            for cap,g in base.groups(probes,o,s):
                for t,k,x in g:
                    a,b,c,l,y=json.loads(next(f))
                    assert (a,b,c,l)==(s,t,k,len(x))and k not in stage
                    assert all(type(i)==int and 0<=i<len(tr)for i in y)
                    assert 1<=len(y)<=cap and tr.eos_token_id not in y[:-1]
                    miss=int(y[-1]!=tr.eos_token_id);assert not miss or len(y)==cap
                    stage[k]=[tr.decode(y,skip_special_tokens=True,clean_up_tokenization_spaces=False),l,len(y),miss]
                    n+=1;cut+=miss;length+=len(y)
            assert meta[s]==dict(stage=s,calls=len(stage),tokens=length,capped=cut)
            records.append(stage)
        assert n==1392 and not f.read().strip()
    return records
def verify(a,job,tr,probes,mass):
    d,trace,trn,doc,env=identify(a,job);rows,plans,banks=design(a,tr)
    assert trn['plan']==hx(plans)
    validate(a,rows,plans,banks,trace)
    pred=decode(d,tr,doc['read']['log'],a.o,probes)
    ledger=[];cost=[];training=[]
    for k,table in enumerate(trace):
        seen={x for s in table['extra']for x in s['keys']}
        assert len(seen)==k*(2 if a.v[0]=='C'else 16)
        assert len(table['extra'])==k*(1 if a.v[1]=='L'else 4)
        assert seen=={x for earlier in trace[:k]for x in earlier['retain']}
        new=table['new'];past=table['extra']
        bill=lambda vs:{s:sum(x[s]for x in vs)for s in ('n','inp','out','padded')}
        extra=bill(past);rec=dict(policy=a.v,stage=k+1,task=table['task'],unique=len(seen),
            resident_payload=sum(mass[x]for x in seen),active_token_bytes=sum((len(rows[x][1])+len(rows[x][2]))*4 for x in seen),
            steps=len(new),repeat_steps=len(past),**bill(new),**{'repeat_'+h:w for h,w in extra.items()})
        shape=[{z:r[z]for z in ('origin','lr','n','inp','out','padded','shapes')}for r in past]
        for r in past:
            assert len(set(r['keys']))==(2 if a.v[0]=='C'else 16)
            if a.v[0]=='C':assert set(collections.Counter(r['keys']).values())=={8}
        ledger.append(rec);cost.append(hx(shape))
        training.append(hx([{z:x[z]for z in ('lr','n','inp','out','padded','keys')}for x in new]))
    return pred,dict(job=job,folder=d.name,receipt=sha(d/'complete.json'),bills=ledger,shape=hx(cost),initial=trace[0]['weights'],
          setup=hx(training),train_s=trn['train'],eval_s=doc['read']['wall'],device=env['gpu'],peak=trn['peak'])
def seal(m,o,draw,*jobs):
    assert len(jobs)in (2,4)
    if len(jobs)==2:jobs=[jobs[0],jobs[0],jobs[1],jobs[1]]
    start=time.monotonic()
    tr=FixedSize(tok(m));probes=base.board(base.opts(m,'S',o),tr)
    mass={z['id']:len((z['prompt']+z['answer']).encode())for block in public(TRAIN).values()for z in block}
    preds={};info={}
    for code,job in zip(CODES,jobs):
        a=opts(m,o,draw,code)
        pred,rec=verify(a,job,tr,probes,mass)
        preds[code]=pred;info[code]=rec
        print('verified',code,job,rec['initial'][:12],round(time.monotonic()-start,1),flush=True)
    assert len(set(hx(x[:2])for x in preds.values()))==1
    assert len(set((x['initial'],x['device'],x['setup'])for x in info.values()))==1
    for v in 'LH':
        assert info['C'+v]['shape']==info['D'+v]['shape']
        for i,j in zip(info['C'+v]['bills'],info['D'+v]['bills']):
            assert all(i[k]==j[k]for k in i if k not in ('policy','resident_payload','active_token_bytes','unique'))
            assert i['unique']*8==j['unique']
    tr.check()
    folder=dest(m,o,draw);folder.mkdir(exist_ok=False,parents=True)
    print('sealed',put(folder/'seal.json',dict(pred=put(folder/'predictions.json',preds),proof=info,pins=auditpins(),
        vocab=tr.original,job=os.environ['SLURM_JOB_ID'],time=time.monotonic()-start)))
def locked(m,o,draw):
    d=dest(m,o,draw);claim=load(d/'seal.json')
    assert claim['pins']==auditpins()and claim['pred']==sha(d/'predictions.json')
    return d,claim,load(d/'predictions.json')
def grade(m,o,draw):
    from score503 import score,test,csvfile,HIDDEN,WHEELS,EVAL,PROBE
    test()
    d,claim,outputs=locked(m,o,draw)
    src=public(PROBE);ref=public(HIDDEN)
    mean=statistics.mean
    items=[];metrics=[];totals=[];cost=[];ledger=[]
    for v in CODES:
        by=[]
        for j,t in enumerate(ORDERS[o]):
            points=[0,j,j+1,15]
            scores={}
            for s in sorted(set(points)):
                part=[]
                for x in src[t]:
                    k=x['id'];y,ni,no,capped=outputs[v][s][k]
                    u=score(t,y,ref[k])
                    items.append(dict(policy=v,stage=s,task=t,id=k,score=u,strict=int(y.strip().lower()==ref[k].lower()),inp=ni,out=no,cap=capped))
                    part.append(u)
                assert len(part)==24
                scores[s]=mean(part)
            b,l,q,z=(scores[s]for s in points)
            by.append(dict(policy=v,task=t,position=j+1,base=b,before=l,own=q,final=z,bwt=z-q,fwt=l-b))
        avg=lambda k,r:mean(x[k]for x in r)
        s=dict(policy=v,base=avg('base',by),immediate=avg('own',by),final=avg('final',by),old=avg('final',by[:-1]),
               newest=by[-1]['final'],bwt=avg('bwt',by[:-1]),fwt=avg('fwt',by[1:]))
        assert abs(s['final']-s['immediate']-14*s['bwt']/15)<1e-9
        metrics.extend(by);totals.append(s)
        details=claim['proof'][v];bills=details['bills'];ledger.extend(bills)
        cost.append(dict(policy=v,unique=max(x['unique']for x in bills),peak=max(x['resident_payload']for x in bills),
             token_bytes=max(x['active_token_bytes']for x in bills),train_s=details['train_s'],eval_s=details['eval_s'],
             **{k:sum(z[k]for z in bills)for k in ('repeat_steps','repeat_n','repeat_inp','repeat_out','repeat_padded')}))
        print('total',v,*[round(s[k]*100,3)for k in ('old','final','immediate','bwt')])
    assert len(items)==4*1392
    files={k:csvfile(d,k,t)for k,t in [('aggregate.csv',totals),('ledger.csv',ledger),('tasks.csv',metrics),
        ('cost.csv',cost),('items.csv',items)]}
    print('graded',put(d/'graded.json',dict(seal=sha(d/'seal.json'),files=files,job=os.environ['SLURM_JOB_ID'],
        scripts={p.name:sha(p)for p in [Path(__file__),EVAL,WHEELS,ROOT/'src/score503.py']})))
if __name__=='__main__':
    os.umask(0o077)
    {'seal':seal,'grade':grade}[sys.argv[1]](*sys.argv[2:])

