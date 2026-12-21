"""Every fresh primitive action, with and without replay of old command positions."""
import sqlite3,os,sys,collections,math,time,functools
import fit608 as origin
from fit608 import ROOT,Path,put,hx,sha,load,data,panel,t,lib,NS,demo,lang,pre
OUT=ROOT/'results/program/616'
DOC=ROOT/'notes/616_pre.md'
def config(m,v):
    assert v in ('A','F')
    a=demo.options(m);a.v=v
    return a
def pins(a):
    sig=origin.pins(a)
    for p in (DOC,Path(__file__),Path(origin.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def order(stages,i,v,sizes):
    fresh=[r['key']for r in stages[i]]
    bank=sorted((r['key']for b in stages[:i]for r in b),key=lambda k:hx([data.SEED,'previous',k]))[:256]
    assert len(set(bank))==len(bank)and not set(fresh)&set(bank)
    def positions(games):return [key+'_'+str(j)for key in games for j in range(sizes[key])]
    required=positions(fresh)
    old=bank and v=='A'
    slots=8*math.ceil(len(required)/(6 if i else 8))
    complement=positions(bank) if old else required
    supplement=data.draw(complement,slots-len(required),i,'full')
    chosen=required+supplement
    assert len(chosen)==slots and len(set(supplement))==len(supplement)
    if old:assert not set(required)&set(supplement)
    else:assert set(supplement)<=set(required)
    batches=[]
    for epoch in range(2):
        perm=sorted(range(slots),key=lambda j:hx([data.SEED,'order',i,epoch,j]))
        shuffled=[chosen[j]for j in perm]
        batches.extend(shuffled[j:j+8]for j in range(0,len(shuffled),8))
    assert all(len(b)==8 for b in batches)
    return batches,dict(games=len(fresh),bank=len(bank),required=len(required),slots=slots,
            old=len(supplement)if old else 0,extra=0 if old else len(supplement),steps=len(batches),order=hx(batches))
def prepare(tr,a):
    rows,_,doc,root=pre.approved(tr,a.m,'D')
    examples,materials=pre.archives()
    stages=data.training(materials,a.m,'D')
    sizes={k:len(r['steps'])for k,r in examples.items()}
    assert len(rows)==sum(sizes.values())==doc['positions']==7450
    assert hx(stages)==doc['source']
    plan=[];audit=[]
    for i in range(7):
        batches,rep=order(stages,i,a.v,sizes)
        charge=collections.Counter()
        for batch in batches:charge.update(t.batchcost([rows[k]for k in batch]))
        assert charge['n']==rep['slots']*2
        audit.append(dict(**rep,inputs=charge['inp'],outputs=charge['out'],padded=charge['padded']))
        plan.append(batches)
    assert {k for stage in plan for batch in stage for k in batch}==set(rows)
    assert sum(x['required']for x in audit)==sum(sizes.values())
    return rows,plan,audit,root
def test(m):
    start=time.monotonic()
    tr=panel.FixedSize(t.tokenizer(m));by={}
    for v in 'AF':
        a=config(m,v);sig=pins(a)
        rows,plan,ledger,ref=prepare(tr,a)
        assert sig==pins(a)
        by[v]=ledger
        print('aligned',m,v,[z['slots']for z in ledger],sum(z['old']for z in ledger),flush=True)
        del rows
    tr.check()
    assert by['A'][0]==by['F'][0]and all(x['steps']==y['steps']for x,y in zip(by['A'],by['F']))
    print('verified',put(OUT/m/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],model=m,pins=sig,budgets=by,
                   source=ref,seconds=time.monotonic()-start)))
def folder(a,j):
    return ROOT/'runs'/('full616_'+a.m+'_'+a.v+'_'+j)
def dest(a,j):return OUT/a.m/a.v/j
def path(d,i):return d/(str(i)+'.safetensors')
def verified(a,j):
    d=folder(a,j)
    sig=pins(a);z=dest(a,j)/'checked.json';r=load(z)
    assert r['job']==j and r['file']==sha(d/'seal.json')and load(d/'args.json')==vars(a)
    p=load(d/'seal.json')
    assert p['job']==j and p['pins']==sig and p['trace']==sha(d/'trace.json') and p['archive']==sha(d/'source.tar.gz')
    assert p['env']==sha(d/'environment.json')and p['charges']==r['charges']
    assert p['audit']==sha(OUT/a.m/'audit.json')
    segment=p['parent']!='0'
    assert len(p['charges'])==(7 if segment else 4)
    if segment:
        _,earlier,stamp=first(a,p['parent'])
        assert earlier==r['charges'][:4]and stamp==p['source']
    return d,r['charges'],sha(z)
def first(a,j):
    assert load(folder(a,j)/'seal.json')['parent']=='0'
    d,q,z=verified(a,j)
    assert q[3]['weights']==sha(path(d,3))
    return d,q,z
def approved(a,j):
    d,q,z=verified(a,j)
    assert len(q)==7 and q[6]['weights']==sha(path(d,6))
    return d,q,z
def run(mode,*args):
    assert mode in ('fit','verify')
    start=time.monotonic()
    if mode=='fit':j=os.environ['SLURM_JOB_ID']
    else:j,*args=args
    m,v,parent=args
    assert parent.isdigit()and j!=parent
    a=config(m,v);sig=pins(a)
    source=OUT/m/'audit.json';precheck=load(source)
    assert precheck['model']==m and precheck['pins']==sig
    charges=[];previous='base';stamp='0'
    if parent!='0':
        d0,charges,stamp=first(a,parent)
        previous=charges[-1]['weights']
    d=folder(a,j)
    if mode=='fit':
        import torch
        from schoollm import loadweights,save,verify
        from lmcore import now
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        if parent!='0':loadweights(r,path(d0,3))
        records=[]
    else:
        old=load(d/'seal.json')
        assert old['job']==j and old['parent']==parent and old['source']==stamp and old['pins']==sig
        assert load(d/'args.json')==vars(a)and old['audit']==sha(source)
        assert old['env']==sha(d/'environment.json')and old['trace']==sha(d/'trace.json')and old['archive']==sha(d/'source.tar.gz')
        x=load(d/'environment.json')
        assert x['seed']==a.seed and x['rank']==a.rank and x['model']==load(ROOT/'env'/(m+'.json'))and x['target']=='full'
        tr=panel.FixedSize(t.tokenizer(m));records=load(d/'trace.json')
    rows,schedule,costs,ref=prepare(tr,a)
    assert precheck['budgets'][v]==costs and precheck['source']==ref
    steps=range(4)if parent=='0'else range(4,7)
    for n,i in enumerate(steps):
        order=schedule[i];out=path(d,i)
        if mode=='fit':
            r.net.eval();before=now()
            err=verify(r,[rows[k]for k in order[0]])
            trace=t.learn(r,rows,order,a)
            key=save(r,out)
            records.append(dict(check=err,weights=key,seconds=now()-before,steps=trace))
        record=records[n];trace=record['steps']
        assert record['check']<.025 and record['seconds']>0 and record['weights']==sha(out)
        t.check(a,rows,order,trace)
        fee=costs[i]
        assert len(trace)==fee['steps']and sum(x['n']for x in trace)==fee['slots']*2
        for u,w in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[u]for x in trace)==fee[w]
        charges.append(dict(start=previous,weights=record['weights'],budget=fee,seconds=record['seconds']))
        previous=record['weights']
        print(mode,a.v,i,fee['slots'],round(record['seconds'],2),round(time.monotonic()-start,2),flush=True)
    assert len(records)==len(steps)and len(charges)==steps.stop and sig==pins(a)
    if mode=='fit':
        print('sealed',put(d/'seal.json',dict(job=j,archive=archive,env=sha(d/'environment.json'),trace=put(d/'trace.json',records),
            pins=sig,charges=charges,source=stamp,parent=parent,audit=sha(source),seconds=time.monotonic()-start)))
    else:
        tr.check()
        assert old['charges']==charges
        print('verified',put(dest(a,j)/'checked.json',dict(validator=os.environ['SLURM_JOB_ID'],job=j,file=sha(d/'seal.json'),charges=charges)))
        assert verified(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test(sys.argv[2])
    else:run(*sys.argv[1:])
