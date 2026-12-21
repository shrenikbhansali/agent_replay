"""Independent LoRA fits from two public demonstration histories in each environment bundle."""
import sqlite3,sys,os,collections,time,math
from types import SimpleNamespace as NS
import lesson582 as data
from lesson582 import ROOT,Path,sha,hx,put,load,board,frame,grid,core,deploy,panel,t,json,interface,BUNDLES
from schoollm import tokenize
OUT=ROOT/'results/program/583'
def options(m):
    assert m in t.NAMES
    return NS(m=m,seed=10583,batch=8,slots=128,passes=2,rank=8,lr=.0001)
def folder(a,job):return ROOT/'runs'/('practice583_'+a.m+'_'+job)
def adapter(d,tag):return d/(tag+'.safetensors')
def pins(m):
    files=[*core.files(m),data.DOC,Path(data.__file__),data.LOCK,Path(__file__),Path(panel.__file__),ROOT/'src/seal511.py']
    return dict(files={str(f.resolve().relative_to(ROOT)):sha(f)for f in files},source=data.pins())
def examples(a,doc,pack,u,v,tr):
    bank,rules=data.released(doc,pack,u,v)
    items=[]
    for g in bank:
        past=[]
        for j,r in enumerate(g['steps']):
            cmd=r['cmd'];obs=r['obs'];menu=r['menu']
            if r['legal']:
                assert cmd in data.c.menus('grid',g['goal'],obs,menu,past)
                text=t.question(tr,'grid',g['goal'],obs,menu,past)
                items.append((g['case']+'/'+str(j),text,cmd))
            past.append(dict(obs=obs,menu=menu,cmd=cmd))
    entries={k:(k,x,y)for k,x,y in tokenize(tr,items)}
    assert len(entries)==len(items)==pack[str(u)]['summary'][v]['approved']>0
    assert all(len(y)<=16 for k,x,y in entries.values())
    return entries
def batches(a,contents):
    keys=[]
    for rnd in range(math.ceil(a.slots/len(contents))):
        keys.extend(sorted(contents,key=lambda k:hx([a.seed,'583/draw',rnd,k])))
    keys=keys[:a.slots]
    counts=collections.Counter(keys)
    assert len(keys)==a.slots and len(counts)==min(len(contents),a.slots)
    assert max(counts.values())-min(counts.values())<=1
    seq=[]
    for i in range(a.passes):
        perm=[k for j,k in sorted(enumerate(keys),key=lambda x:hx([a.seed,'583/step',i,x[1],x[0]]))]
        seq.extend(perm[j:j+a.batch]for j in range(0,len(perm),a.batch))
    assert len(seq)==32 and all(len(x)==8 for x in seq)
    return seq
def details(a,d,u,v,doc,pack,tr,r=None,trace=None):
    tag=str(u)+v;file=adapter(d,tag)
    table=examples(a,doc,pack,u,v,tr)
    seq=batches(a,table)
    if r is not None:
        import torch
        from lmcore import now
        from schoollm import save,verify
        r.reset()
        # Every history starts from the same untouched adapter and optimizer.
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        t0=now()
        error=verify(r,[table[k]for k in seq[0]])
        log=t.learn(r,table,seq,a);net=save(r,file)
        trace=dict(records=log,seconds=now()-t0,error=error,file=net)
    assert trace['file']==sha(file) and trace['error']<.025 and trace['seconds']>0
    log=trace['records'];t.check(a,table,seq,log)
    totals={k:sum(z[k]for z in log)for k in ('inp','out','padded','n')}
    assert totals['n']==a.passes*a.slots
    sig=dict(name=tag,history=hx(table),steps=hx(seq),unique=len({k for b in seq for k in b}),
             file=trace['file'],seconds=trace['seconds'],loss_start=log[0]['loss'],loss_end=log[-1]['loss'],**totals)
    return trace,sig
def stream():
    for u in BUNDLES:
        for v in ('DC'if u%2==0 else'CD'):yield u,v
def reference(a,job):
    d=folder(a,job);p=load(d/'complete.json')
    assert p['job']==job and vars(a)==load(d/'args.json')
    assert p['pins']==pins(a.m)and p['source']==sha(d/'source.tar.gz')and p['trace']==sha(d/'trace.json')
    assert p['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['seed']==a.seed and env['target']=='full'
    return d,p
def checked(a,job):
    d,p=reference(a,job)
    f=OUT/a.m/job/'verified.json';q=load(f)
    assert q['model']==a.m and q['job']==job and q['training']==sha(d/'complete.json')
    assert q['runs']==p['runs'] and len(p['runs'])==16
    return d,{r['name']:r['file']for r in p['runs']},sha(f)
def run(command,*args):
    assert command in ('fit','verify','audit')
    if command=='verify':job,m=args
    else:job=os.environ['SLURM_JOB_ID'];[m]=args
    a=options(m)
    with interface.session():
        start=time.monotonic()
        doc,pack=data.access()
        if command=='audit':
            tr=panel.FixedSize(t.tokenizer(a.m))
            result={}
            for u,v in stream():
                table=examples(a,doc,pack,u,v,tr);seq=batches(a,table)
                result[str(u)+v]=dict(history=hx(table),steps=hx(seq),unique=len(table))
            tr.check()
            print('audit',hx(result),len(result))
            return
        if command=='fit':
            import torch
            d=folder(a,job);d.mkdir(parents=True,exist_ok=False)
            sig=pins(m);archive=panel.snapshot(d,sig);put(d/'args.json',vars(a))
            torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
            r=t.actor(m,d,a.seed,a.lr)
            tr=r.tok;traces={}
        else:
            d,p=reference(a,job);traces=load(d/'trace.json')
            r=None;tr=panel.FixedSize(t.tokenizer(a.m))
        reports=[]
        for u,v in stream():
            tag=str(u)+v
            traces[tag],report=details(a,d,u,v,doc,pack,tr,r,traces.get(tag))
            reports.append(report)
            print(command,tag,report['n'],report['unique'],round(report['seconds'],2),round(time.monotonic()-start,1),flush=True)
        assert len({z['file']for z in reports})==len(traces)==len(reports)==16
        if command=='fit':
            assert sig==pins(m)
            print('sealed',put(d/'complete.json',dict(job=job,pins=sig,source=archive,trace=put(d/'trace.json',traces),
                      env=sha(d/'environment.json'),runs=reports,seconds=time.monotonic()-start)))
        else:
            tr.check()
            assert p['runs']==reports
            f=OUT/m/job;f.mkdir(parents=True,exist_ok=False)
            print('verified',put(f/'verified.json',dict(job=job,model=m,training=sha(d/'complete.json'),
                  verifier=os.environ['SLURM_JOB_ID'],runs=reports,seconds=time.monotonic()-start)))
            checked(a,job)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
