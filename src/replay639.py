"""Replay calls from released demonstrations only. Updated exposure and reweighting controls."""
import sqlite3,os,sys,time,itertools,collections,math
import diagnose637 as diag
from diagnose637 import ROOT,Path,hx,put,sha,load,cold,t,panel,data,lib
OUT=ROOT/'results/program/639'
STUDY=10639
CHOICES={'basic':'ABMLX','target':'UDRFGHSZ','dose':'MKLY'}
STEPS=(24,96)
def config(m,base,k,series):
    a=diag.conf(m,base);a.k=int(k);a.series=series
    assert a.k in diag.K and series in CHOICES
    return a
def pins(a):
    s=diag.pins(a)
    for p in (Path(__file__),Path(diag.__file__)):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def folder(a,j):return ROOT/'runs'/('_'.join(['replay639',a.m,a.base,str(a.k),a.series,j]))
def dest(a):return OUT/a.m/a.base/str(a.k)/a.series
def path(d,key):return d/(key+'.safetensors')
def identity(a):return diag.source(a)
def repeat(pools,p,n):
    return [q for i in range(math.ceil(n/len(pools[p])))for q in sorted(pools[p],key=lambda x:hx([STUDY,'draw',p,i,x]))][:n]
def noisy(pool,key,pos):
    # One independent exponential race for each slot. Same underlying draws for all rules.
    return -math.log((1+int(hx([STUDY,'race',pool,key,pos])[:12],16))/(2**48+1))
def lottery(a):
    old,late,pool,early,bank,group=diag.examples(a.k)
    lines,seal=diag.locked(diag.conf(a.m,a.base))
    errors,report=diag.details(lines,a.k)
    texts,index,_,ref=diag.release(a.k)
    records={x['key']:x for x in old+late}
    pools={s:[key for key in group if group[key]==s]for s in 'EAB'}
    pools['N']=pools['A']+pools['B']
    draws={p:repeat(pools,p,96)for p in 'EAB'}
    selections={};material={}
    for p in ('E','N'):
        items=pools[p];relabel=dict(zip(items,sorted(items,key=lambda j:hx([STUDY,'perm',p,j]))))
        # Permute identities after sampling so every multiplicity is preserved.
        for idx in range(32 if p=='E'else 96):
            exp={j:noisy(p,j,idx)for j in items}
            for v in 'UDR':
                c='L'if v=='R'else '0'
                val=min(items,key=lambda q:exp[q]/(1 if v=='U'else 1+3*errors[q][c]['error']))
                material.setdefault(v+p,[]).append(val)
                if v!='U':material.setdefault(('F'if v=='D'else 'G')+p,[]).append(relabel[val])
    for n in STEPS:
        for v in CHOICES[a.series]:
            m=n//3;slots=m+n
            if a.series in ('basic','dose'):
                fresh=draws[v][:n]if v in 'AB'else [q for ab in zip(draws['A'][:n//2],draws['B'][:n//2])for q in ab]
                keys=draws['E'][:m]+fresh
                codes=['LL'if v in 'LY'else '0L'if v=='X'else '00']*slots
            else:
                keys=[];codes=[]
                for p,b in [('E',m),('N',n)]:
                    for i in range(b):
                        if v in 'HSZ':
                            # Pick alternating diagnosis in each task pool, balanced in count.
                            w=('FG'if v=='Z'else 'DR')[i%2]
                            c='0L'[(i%2)^int(v=='S')];codes.append(c*2)
                        else:w=v;codes.append('0L')
                        keys.append(material[w+p][i])
            assert len(keys)==slots==len(codes)and all(group[q]=='E'for q in keys[:m])and all(group[q]!='E'for q in keys[m:])
            epochs=4 if v in 'KY'else 2
            plan=[]
            for epoch in range(epochs):
                order=sorted(range(slots),key=lambda j:hx([STUDY,'shuffle',epoch,j]))
                stream=[codes[j][epoch%2]+keys[j]for j in order]
                plan.extend(stream[i:i+8] for i in range(0,slots,8))
            assert len(plan)==epochs*slots//8 and all(len(q)==8 for q in plan)
            info=dict(slots=slots,fresh=n,earlier=m,epochs=epochs,unique=len(set(keys[m:])),pastUnique=len(set(keys[:m])),
                repeats=max(collections.Counter(keys).values()),nA=sum(group[j]=='A'for j in keys),nB=sum(group[j]=='B'for j in keys),
                sampledErrors={p+c:sum(errors[q][c]['error']for q in keys if q in pools[p])for p in ('E','N')for c in '0L'},
                prior=hx(keys[:m]),selected=hx(keys),near=sum(w.count('L')for w in codes)*(epochs//2))
            selections[v+str(n)]=plan,info
    wanted={q for plan,_ in selections.values()for b in plan for q in b}
    examples=[(q,texts[index[q[0]][q[1:]]],records[q[1:]]['call'])for q in sorted(wanted)]
    return examples,selections,dict(corpus=ref,diagnosis=seal,scores=hx(errors),totals=report,assignments=hx(selections))
def prepare(tr,a):
    examples,program,meta=lottery(a)
    rows=cold.encoded(tr,examples)
    ledger={}
    for label,(batches,fee)in program.items():
        z=cold.costs(rows,batches,dict(fee,slots=fee['slots']*fee['epochs']//2))
        ledger[label]=dict(z,slots=fee['slots'])
    return rows,{v:b for v,(b,f)in program.items()},dict(materials=meta,examples=hx(rows),fees=ledger)
def origin(a,j):
    d=folder(a,j);doc=load(d/'sealed.json')
    assert doc['job']==j and doc['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert doc['source']==identity(a)[1]and doc['audit']==sha(dest(a)/'audit.json')
    assert doc['archive']==sha(d/'source.tar.gz') and doc['traces']==sha(d/'traces.json')and doc['env']==sha(d/'environment.json')
    e=load(d/'environment.json')
    assert e['model']==load(ROOT/'env'/(a.m+'.json'))and e['seed']==a.seed and e['rank']==a.rank and e['target']=='full'
    return d,doc
def access(a,j):
    d,x=origin(a,j);p=dest(a)/j/'checked.json';r=load(p)
    assert r['job']==j and r['receipt']==sha(d/'sealed.json')and x['charges']==r['charges']
    return d,x['charges'],sha(p)
def run(mode,*args):
    tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    assert mode in ('audit','fit','verify')
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pins(a)
    audit=dest(a)/'audit.json'
    if mode=='audit':
        tr=panel.FixedSize(t.tokenizer(a.m))
        _,_,check=prepare(tr,a);tr.check()
        print('counts',[(k,z['unique'],z['inputs'])for k,z in check['fees'].items()])
        assert sig==pins(a)
        print('verified',put(audit,dict(args=vars(a),pins=sig,job=job,check=check)));return
    base,ref=identity(a);cert=load(audit);charges={}
    if mode=='fit':
        import torch
        from schoollm import save,verify,loadweights
        from lmcore import now
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok;traces={}
    else:
        d,doc=origin(a,j);traces=load(d/'traces.json');tr=panel.FixedSize(t.tokenizer(a.m))
    rows,plan,check=prepare(tr,a)
    assert cert['pins']==sig and cert['args']==vars(a)and cert['check']==check
    for v,batches in plan.items():
        fee=check['fees'][v];out=path(d,v)
        if mode=='fit':
            r.reset();loadweights(r,base);r.net.eval()
            start=now();err=verify(r,[rows[k]for k in batches[0]])
            trace=t.learn(r,rows,batches,a);after=save(r,out)
            traces[v]=dict(error=err,trace=trace,weight=after,seconds=now()-start)
        z=traces[v];rec=z['trace']
        assert z['error']<.025 and z['weight']==sha(out) and z['seconds']>0
        t.check(a,rows,batches,rec)
        for n,m in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(x[n]for x in rec)==fee[m]
        charges[v]=dict(start=ref['file'],weights=z['weight'],seconds=z['seconds'],budget=fee)
        print(mode,v,fee['slots'],round(z['seconds'],2),round(time.monotonic()-tic,2),flush=True)
    assert sig==pins(a)and set(traces)==set(charges)==set(plan)
    if mode=='fit':
        print('sealed',put(d/'sealed.json',dict(job=job,pins=sig,source=ref,archive=archive,traces=put(d/'traces.json',traces),
              audit=sha(audit),charges=charges,env=sha(d/'environment.json'),seconds=time.monotonic()-tic)))
    else:
        tr.check();assert doc['charges']==charges
        print('verified',put(dest(a)/j/'checked.json',dict(job=j,validator=job,receipt=sha(d/'sealed.json'),charges=charges)))
        assert access(a,j)[1]==charges
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
