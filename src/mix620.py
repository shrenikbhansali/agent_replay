"""Within-slot practice with and without matched retrieval, using only the permitted earlier prefix."""
import sqlite3,sys,time,os,collections,functools,itertools
import ask599 as ask
from ask599 import ROOT,Path,sha,hx,put,load,data,lib,fits,t,panel,NS,lang
from schoollm import tokenize
DOC=ROOT/'notes/620_pre.md'
OUT=ROOT/'results/program/620'
MAP={'X':'D','Y':'T'}
def conf(m,j):
    a=fits.options(m)
    assert j.isdigit()
    a.clean=j
    return a
def pins(a):
    z=ask.pins(a.m)
    for p in (Path(__file__),DOC,Path(ask.__file__)):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def folder(a,j):return ROOT/'runs'/('mix620_'+a.m+'_'+a.clean+'_'+j)
def dest(a):return OUT/a.m/a.clean
def path(d,v,i):return d/(v+str(i)+'.safetensors')
def design(stages,bank,i,tr,limits):
    plain,cost=data.schedule(stages,i)
    history=ask.store(stages,i-1)
    assert len(history)==96
    visible={x['key']:x for s in stages[:i+1]for x in s}
    assert not set(x['key']for x in stages[i])&set(x['key']for x in history)
    trace={};raw=[];batches=[];parity=collections.Counter()
    take=sorted(range(128),key=lambda j:hx([10620,'exposure',i,j]))
    shown=set(take[:64])
    for epoch in (0,1):
        seq=sorted(range(128),key=lambda j:hx([data.SEED,'order',i,epoch,j]))
        flat=sum(plain[16*epoch:16*(epoch+1)],[])
        assert len(flat)==len(seq)==128
        slot=dict(zip(seq,flat))
        if not epoch:first=slot
        else:assert slot==first
        keys=[]
        for loc,key in zip(seq,flat):
            use=(loc in shown)!=bool(epoch)
            linked=[s for s in history if s['key']!=key]
            x=visible[key]
            near=data.neighbors(x['q'],linked,3)if use else []
            assert (not use or len(near)==3) and key not in [p['key']for p in near]
            tag=str(epoch)+'_'+str(loc)
            trace[tag]=[key,[p['key']for p in near]]
            parity[loc]+=int(use)
            raw.append((tag,data.message(x,bank,near),x['call']))
            keys.append(tag)
        batches.extend(keys[j:j+8]for j in range(0,len(keys),8))
    assert len(trace)==256 and len(parity)==128 and set(parity.values())=={1}
    assert [[trace[k][0]for k in b]for b in batches]==plain
    rows={k:(k,x,y)for k,x,y in tokenize(tr,raw)}
    billing=collections.Counter()
    for b in batches:billing.update(t.batchcost([rows[k]for k in b]))
    assert limits['order']==hx(plain) and limits['steps']==len(batches)==32 and billing['n']==256
    assert billing['out']==limits['outputs'] and billing['inp']>limits['inputs']
    assert all(rows['0_'+str(j)][2]==rows['1_'+str(j)][2]for j in range(128))
    report=dict(**cost,steps=len(batches),order=hx(batches),lottery=hx(plain),rows=hx(rows),memory=hx(history),
             trace=hx(trace),inputs=billing['inp'],outputs=billing['out'],padded=billing['padded'],examples=128*3)
    return rows,batches,report
def access(a,j):
    d=folder(a,j);z=dest(a)/j/'checked.json'
    x=load(d/'sealed.json');w=load(z)
    assert x['job']==j and load(d/'args.json')==vars(a)and w['file']==sha(d/'sealed.json')
    assert x['archive']==sha(d/'source.tar.gz')and x['pins']==pins(a)and x['env']==sha(d/'environment.json')
    assert x['traces']==sha(d/'traces.json')and x['audit']==sha(dest(a)/'audit.json')
    assert x['source']==fits.access(a.m,a.clean)[2]
    assert w['reports']==x['reports']and w['job']==j
    assert {v+str(i)for v in MAP for i in range(1,7)}==set(x['reports'])
    return d,w['reports'],sha(z)
def run(mode,*args):
    job=os.environ['SLURM_JOB_ID'];start=time.monotonic()
    assert mode in ('audit','fit','verify')
    if mode=='verify':j,*args=args
    else:j=job
    a=conf(*args);sig=pins(a);d=folder(a,j)
    base,original,ref=fits.access(a.m,a.clean)
    bank,hist=data.verified()
    report={};budgets={};audit=dest(a)/'audit.json'
    if mode!='audit':
        cert=load(audit);assert cert['source']==ref and cert['pins']==sig and cert['args']==vars(a)
    if mode=='fit':
        import torch
        from schoollm import loadweights,save,verify
        from lmcore import now
        d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok;traces={}
    else:
        tr=panel.FixedSize(t.tokenizer(a.m))
        if mode=='verify':
            x=load(d/'sealed.json');traces=load(d/'traces.json');env=load(d/'environment.json')
            assert x['pins']==sig and x['job']==j and x['source']==ref and load(d/'args.json')==vars(a)
            assert x['archive']==sha(d/'source.tar.gz')and x['traces']==sha(d/'traces.json')and x['env']==sha(d/'environment.json')
            assert env['model']==load(ROOT/'env'/(a.m+'.json')) and env['target']=='full'and env['seed']==a.seed and env['rank']==a.rank
    for v,w in MAP.items():
        stages=data.training(hist,a.m,w)
        initial=fits.path(base,w,0);prior=original[fits.name(w,0)]['weights']
        assert sha(initial)==prior
        if mode=='fit':r.reset();loadweights(r,initial)
        for i in range(1,7):
            tag=v+str(i);out=path(d,v,i);paired=original[fits.name(w,i)]
            assert hx(stages[:i+1])==paired['history']
            rows,batches,z=design(stages,bank,i,tr,paired['budget']);budgets[tag]=z
            if mode=='audit':continue
            assert z==cert['budgets'][tag]
            if mode=='fit':
                r.net.eval();before=now()
                error=verify(r,[rows[k]for k in batches[0]])
                log=t.learn(r,rows,batches,a);stamp=save(r,out)
                traces[tag]=dict(check=error,steps=log,seconds=now()-before,weights=stamp)
            rec=traces[tag];log=rec['steps']
            assert rec['check']<.025 and rec['seconds']>0 and rec['weights']==sha(out)
            t.check(a,rows,batches,log)
            for k,p in [('inp','inputs'),('out','outputs'),('padded','padded')]:assert sum(x[k]for x in log)==z[p]
            report[tag]=dict(start=prior,weights=rec['weights'],budget=z,history=paired['history'],time=rec['seconds'])
            prior=rec['weights']
            print(mode,v,i,z['inputs'],round(rec['seconds'],2),round(time.monotonic()-start,1),flush=True)
    assert pins(a)==sig and len(budgets)==12
    if mode!='fit':tr.check()
    if mode=='audit':
        print('verified',put(audit,dict(job=job,pins=sig,source=ref,budgets=budgets,args=vars(a))))
    elif mode=='fit':
        print('sealed',put(d/'sealed.json',dict(job=j,archive=archive,pins=sig,env=sha(d/'environment.json'),source=ref,
               traces=put(d/'traces.json',traces),audit=sha(audit),reports=report)))
    else:
        assert x['reports']==report and x['audit']==sha(audit)
        print('verified',put(dest(a)/j/'checked.json',dict(job=j,validator=job,file=sha(d/'sealed.json'),reports=report)))
        assert access(a,j)[1]==report
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
