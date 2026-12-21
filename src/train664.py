"""One trajectory reservoir and a growing executable vocabulary. No evaluation inputs."""
import sqlite3,sys,os,time,itertools,collections,math,functools
import cold648 as cold
import arrive628 as rank
import reissue663 as cur
from cold648 import ROOT,Path,hx,sha,put,load,panel,t,lang,data,demo,lib
OUT=ROOT/'results/program/664'
SEED=10664
def config(m,order,choice):
    a=cold.config(m,'C')
    assert order in ('1','2','3')and len(choice)==2 and choice[0]in 'RV' and choice[1]in 'MLXSPTA'
    a.order=order;a.choice=choice
    return a
def pins(a):
    x=cold.pins(a)
    for p in (Path(__file__),Path(cold.__file__),Path(rank.__file__),Path(cur.__file__),cur.DOC,cur.LOCK):
        x['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    assert cur.pins()==load(cur.LOCK)['pins']
    return x
@functools.lru_cache(None)
def released(order,i):
    block=cur.get(order,i)
    assert len(block)==len({x['case']for x in block})==32
    return block
@functools.lru_cache(None)
def state(order,i):
    assert 0<=i<6
    batches=[released(order,j)for j in range(i+1)]
    bank=lib.learn(sum(batches,[]))
    # Training state is regenerated from the past only.
    prior=state(order,i-1)[0]if i else {}
    assert len(bank)==i+1 and all(c in bank and bank[c]['steps']==s['steps']for c,s in prior.items())
    items=[]
    for j,block in enumerate(batches):
        for g in block:
            x=cold.unit(g,bank)
            if x:
                x=dict(**x,at=j)
                assert x['call'].split(' | ')[0]in (bank if j==i else prior)
                items.append(x)
    assert len({x['key']for x in items})==len(items)
    mem=sorted(items,key=lambda x:hx([SEED,'store',x['key']]))[:96]
    return bank,mem,[x for x in items if x['at']==i]
def select(xs,n,i,kind):
    counts=collections.Counter();out=[]
    for draw in range(math.ceil(n/len(xs))):
        for x in sorted(xs,key=lambda x:hx([SEED,'draw',i,kind,draw,x['key']])):
            j=counts[x['key']]
            out.append((x,j%2))
            counts[x['key']]+=1
            if len(out)==n:return out
    assert len(out)==n;return out
def allocation(a,i):
    bank,mem,new=state(a.order,i)
    assert 3<=len(new)<=32
    old=state(a.order,i-1)[1]if i else []
    n=64 if i and a.choice[1]!='S'else 0
    previous=select(old,n,i,'prior')if n and a.choice[1]!='P'else []
    fresh=select(new,64+n-len(previous),i,'latest')
    return previous+fresh,len(previous)
def prepare(tr,a,i):
    bank,mem,new=state(a.order,i)
    chosen,old=allocation(a,i)
    keys=[x['key']for x,j in chosen]
    texts={};nearby={};raw=[];shown=0
    second={g['case']:g['second']for k in range(i+1)for g in released(a.order,k)}if a.choice[0]=='V'else {}
    for epoch in range(2):
        order=sorted(range(len(chosen)),key=lambda j:hx([SEED,'shuffle',i,epoch,j]))
        feed=[]
        for j in order:
            x,b=chosen[j];u=x['key'];age=x['at']
            assert age<=i
            item=x if not(b and second)else dict(x,q=second[u])
            style=a.choice[1]
            full=style in 'LT'or (style=='X'and epoch==1)
            bits=state(a.order,age)if style in 'TA'else (bank,mem,None)
            shown+=int(full)
            key=hx([item,full])
            if key not in texts:
                shownbank,archive,_=bits
                assert lib.decode(item['call'],shownbank)
                allowed=[z for z in archive if z['key']!=u and data.lessons.norm(z['q'])!=data.lessons.norm(item['q'])]
                near=rank.rank(item,allowed,'L')if full else []
                assert len(near)==3*int(full)
                texts[key]=(key,cold.message(item,shownbank,near),item['call'])
                nearby[key]=[z['key']for z in near]
            feed.append(key)
        raw.extend([feed[k:k+a.batch]for k in range(0,len(feed),a.batch)])
    assert all(len(b)==a.batch for b in raw)
    rows=cold.encoded(tr,texts.values())
    stats=cold.costs(rows,raw,dict(slots=len(chosen),old=old,examples=len(new),unique=len(set(keys)),sequence=hx(keys),
          identity=hx(sorted((x['key'],j)for x,j in chosen)),inventory=hx(bank),memory=hx(mem),code=hx(rows),
          prompts=hx(texts),retrieval=hx(nearby),augmented=shown,prior=len(set(keys[:old]))))
    return rows,raw,stats
def folder(a,job):return ROOT/'runs'/('_'.join(['train664',a.m,a.order,a.choice,job]))
def path(d,i):return d/(str(i)+'.safetensors')
def dest(a):return OUT/a.m/a.order/a.choice
def reference(a,j):
    d=folder(a,j);p=load(d/'seal.json')
    assert p['job']==j and p['pins']==pins(a)and vars(a)==load(d/'args.json')
    assert p['archive']==sha(d/'source.tar.gz') and p['trace']==sha(d/'trace.json')
    assert p['env']==sha(d/'environment.json')
    x=load(d/'environment.json')
    assert x['seed']==a.seed and x['rank']==a.rank and x['model']==load(ROOT/'env'/(a.m+'.json'))and x['target']=='full'
    return d,p
def approved(a,j):
    d,p=reference(a,j)
    z=dest(a)/j/'checked.json';r=load(z)
    assert r['job']==j and r['file']==sha(d/'seal.json') and p['charges']==r['charges']
    assert all(c['weights']==sha(path(d,i))for i,c in enumerate(p['charges']))
    return d,r['charges'],sha(z)
def run(mode,*args):
    start=time.monotonic();assert mode in ('verify','fit')
    if mode=='verify':j,*args=args
    else:j=os.environ['SLURM_JOB_ID']
    a=config(*args);sig=pins(a);d=folder(a,j)
    if mode=='fit':
        import torch
        from schoollm import save,verify
        from lmcore import now
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        records=[]
    else:
        d,old=reference(a,j);tr=panel.FixedSize(t.tokenizer(a.m));records=load(d/'trace.json')
    charges=[];prev='base'
    for i in range(6):
        rows,order,fee=prepare(tr,a,i)
        out=path(d,i)
        if mode=='fit':
            r.net.eval();before=now()
            error=verify(r,[rows[k]for k in order[0]])
            trace=t.learn(r,rows,order,a);stamp=save(r,out)
            records.append(dict(check=error,weights=stamp,seconds=now()-before,steps=trace))
        record=records[i];trace=record['steps']
        assert record['check']<.025 and record['seconds']>0 and record['weights']==sha(out)
        t.check(a,rows,order,trace)
        assert len(trace)==fee['steps']and sum(x['n']for x in trace)==fee['slots']*2
        for u,v in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[u]for x in trace)==fee[v]
        charges.append(dict(start=prev,weights=record['weights'],budget=fee,seconds=record['seconds']))
        prev=record['weights']
        print(mode,a.choice,i,fee['slots'],round(record['seconds'],2),round(time.monotonic()-start,2),flush=True)
    assert len(records)==len(charges)==6 and sig==pins(a)
    if mode=='fit':
        print('sealed',put(d/'seal.json',dict(job=j,archive=archive,env=sha(d/'environment.json'),trace=put(d/'trace.json',records),
              pins=sig,charges=charges,seconds=time.monotonic()-start)))
    else:
        tr.check()
        assert old['charges']==charges
        print('verified',put(dest(a)/j/'checked.json',dict(validator=os.environ['SLURM_JOB_ID'],job=j,file=sha(d/'seal.json'),
                charges=charges,seconds=time.monotonic()-start)))
        assert approved(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
