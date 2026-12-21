"""Controlled updates after a release. All practices have identical old commands and step counts."""
import sqlite3,os,sys,time,itertools,collections,math
import arrive628 as choose
from arrive628 import ROOT,Path,hx,put,sha,load,cold,t,panel,data,lib
OUT=ROOT/'results/program/631'
DOC=ROOT/'notes/631_pre.md'
CHOICES=('A','B','M')
STEPS=(24,96)
STUDY=10631
def config(m,base,k='8'):
    a=cold.config(m,'D')
    a.base=base;a.k=int(k)
    assert a.k in (4,8,16,32)and a.base.isdigit()
    return a
def pins(a):
    s=cold.pins(a)
    for p in (Path(__file__),Path(choose.__file__),DOC):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def folder(a,j):return ROOT/'runs'/('_'.join(['spend631',a.m,a.base,str(a.k),j]))
def dest(a):return OUT/a.m/a.base/str(a.k)
def path(d,key):return d/(key+'.safetensors')
def identity(a):
    source,stats,seal=cold.approved(cold.config(a.m,'D'),a.base)
    z=cold.path(source,6)
    assert stats[6]['weights']==sha(z)
    return z,dict(file=stats[6]['weights'],receipt=seal)
def old():
    earlier=sum(choose.earlier(),[])
    return sorted([row for row in earlier if row['approved']],key=lambda r:hx([data.SEED,'previous',r['case']]))[:256]
def lottery(a):
    bank=old();later=choose.stream(a.k);assert len(later)==2*a.k
    records={'E':bank,'A':[r for r in later[::2]if r['approved']],'B':[r for r in later[1::2]if r['approved']]}
    inv={r['case']:r for r in bank+later}
    assert len(inv)==len(bank)+2*a.k
    pools={label:[r['case']+'_'+str(j)for r in g for j in range(len(r['steps']))]for label,g in records.items()}
    if a.k==8:assert len(pools['A'])==117 and len(pools['B'])==55
    draws={k:[q for i in range(math.ceil(96/len(v)))for q in sorted(v,key=lambda q:hx([STUDY,'draw',i,k,q]))][:96]for k,v in pools.items()}
    selections={}
    for n in STEPS:
        past=draws['E'][:n//3];slots=n+len(past)
        for v in CHOICES:
            bundle=draws[v][:n]if v!='M'else [z for pair in zip(draws['A'][:n//2],draws['B'][:n//2])for z in pair]
            assert len(bundle)==n and not set(bundle)&set(past)
            keys=past+bundle
            record=[]
            for epoch in range(2):
                stream=[keys[j]for j in sorted(range(slots),key=lambda j:hx([STUDY,'shuffle',epoch,j]))]
                record.extend(stream[j:j+8]for j in range(0,slots,8))
            assert len(record)==slots//4 and all(len(row)==8 for row in record)
            report=dict(available={k:len(v)for k,v in pools.items()},slots=slots,earlier=len(past),fresh=n,
                nA=sum(q in pools['A']for q in bundle),nB=sum(q in pools['B']for q in bundle),
                unique=len(set(bundle)),repeats=max(collections.Counter(bundle).values()),prior=hx(past))
            selections[v+str(n)]=(record,report)
    return inv,selections,dict(bank=hx(bank),arrival=hx(later),assignments=hx(selections))
def prepare(tr,a):
    index,program,meta=lottery(a)
    wanted={k for batches,fee in program.values()for b in batches for k in b}
    games={k.rsplit('_',1)[0]for k in wanted}
    rows=cold.encoded(tr,(x for key in sorted(games)for x in cold.actions(index[key])if x[0]in wanted))
    assert set(rows)==wanted
    ledger={label:cold.costs(rows,batches,fee)for label,(batches,fee)in program.items()}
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
