"""Dispersed human wordings. Advance the learner only after producing the previous block's calls."""
import sqlite3,os,sys,itertools,collections,functools,time
import access670 as source
import train664 as fit
from train664 import ROOT,Path,hx,sha,put,load,panel,t,cold,lib,lang,data
import arrive628 as choose
from arrive628 import gen,CAP
OUT=ROOT/'results/program/671'
SEED=10671
def config(m,code,v):
    a=cold.config(m,'C')
    assert code in source.CODES and v in ('M','L')
    a.code=code;a.learn=v
    return a
def pins(a):
    z=cold.pins(a)
    for p in [Path(__file__),Path(cold.__file__),Path(source.__file__),Path(choose.__file__),Path(choose.grammar.__file__),
      Path(gen.__file__),source.DOC,source.LOCK,source.audit.DOC]:
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    assert source.pins()==load(source.LOCK)['pins']
    return z
def folder(a,j):return ROOT/'runs'/('_'.join(['online671',a.m,a.code,a.learn,j]))
def dest(a):return OUT/a.m/a.code/a.learn
def confirmed(a):
    d=dest(a);p=d/'checked.json';r=load(p)
    logs,z=origin(a,r['job'])
    assert r['digest']==sha(logs/'sealed.json')and sha(d/'calls.json')==r['calls']
    return load(d/'calls.json'),sha(p)
@functools.lru_cache(None)
def prefix(code,i):
    rows=source.release(code,'train',i);assert len(rows)==16
    seen=dict(prefix(code,i-1)[0])if i else {}
    for x in rows:seen.setdefault(x['case'],x)
    bank=lib.learn(list(seen.values()))
    assert len(bank)==i//4+1
    mem=[q for x in seen.values()if(q:=cold.unit(x,bank))][-96:]
    fresh=[z for x in rows if(z:=cold.unit(x,bank))]
    assert len({r['key']for r in mem})==len(mem) and len(fresh)>=8
    return seen,bank,mem,fresh
def fill(group,i,name):
    return [r for j in range(3)for _,r in sorted(enumerate(group),key=lambda p:hx([SEED,'draw',i,name,j,p[0]]))][:16]
def practice(tr,a,i):
    seen,bank,mem,new=prefix(a.code,i)
    old=prefix(a.code,i-1)[2]if i else []
    intake=fill(new,i,'new');prev=fill(old,i,'prior')if old else []
    items=prev+intake
    assert len(items)==16+16*(i>0)
    table={};cites={}
    for z in items:
        k=hx(z)
        if k in table:continue
        pool=[x for x in mem if x['key']!=z['key']and data.lessons.norm(z['q'])!=data.lessons.norm(x['q'])]
        near=choose.rank(z,pool,'L')if a.learn=='L'else []
        assert len(near)==3*int(a.learn=='L') and all(z['key']!=y['key']for y in near)
        table[k]=(k,cold.message(z,bank,near),z['call']);cites[k]=[y['key']for y in near]
    text=cold.encoded(tr,table.values())
    batches=[]
    for j in range(2):
        keys=[hx(items[k])for k in sorted(range(len(items)),key=lambda k:hx([SEED,'mix',i,j,k]))]
        batches.extend([keys[c:c+a.batch]for c in range(0,len(keys),a.batch)])
    budget=cold.costs(text,batches,dict(slots=len(items),old=len(prev),valid=len(new),trials=len({x['key']for x in items}),
      feed=hx(items),unique=len(table),prompts=hx(table),cites=hx(cites),bank=hx(bank),memory=hx(mem),tokens=hx(text)))
    return text,batches,budget
def request(code,i):
    return source.release(code,'read',str(i//4)+'n'if i%4==3 else i+1)
def queries(code,i):
    seen,bank,mem,_=prefix(code,i);new=i%4==3
    tasks=request(code,i)
    assert len(tasks)==(84 if new else 16)
    assert not new or not {x['case']for x in tasks}&set(seen)
    messages={};meta={}
    for x in tasks:
        k=x['key'];assert k not in meta
        q=dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))
        tags={}
        for tag in 'OLH':
            items=mem if tag!='H'else [y for y in mem if y['key']!=q['key']]
            near=choose.rank(q,items,'L')if tag!='O'else []
            assert len(near)==3*(tag!='O')
            msg=cold.message(q,bank,near);ref=hx(msg)
            assert messages.setdefault(ref,msg)==msg
            tags[tag]=dict(prompt=ref,cited=[r['key']for r in near])
        if x['case']not in seen:assert tags['L']==tags['H']
        meta[k]=dict(case=x['case'],seen=int(x['case'] in seen),stored=int(any(x['case']==r['key'] for r in mem)),routes=tags)
    return messages,meta,bank
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and z['config']==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    assert z['out']==sha(d/'results.json')and z['last']==sha(d/'final.safetensors')
    return d,z
def main(mode,*args):
    assert mode in ('train','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);stamp=pins(a)
    if mode=='train':
        import torch
        from schoollm import save,verify
        d=folder(a,j);d.mkdir(parents=True,exist_ok=False);code=panel.snapshot(d,stamp)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
        runs=[]
    else:
        d,z=origin(a,j);runs=load(d/'results.json');tr=panel.FixedSize(t.tokenizer(a.m))
    readers={};lines=[];bills=[];distinct=0
    for i in range(24):
        text,steps,budget=practice(tr,a,i)
        if mode=='train':
            r.net.eval();test=verify(r,[text[k]for k in steps[0]])
            trace=t.learn(r,text,steps,a)
            r.net.eval()
        else:test=runs[i]['test'];trace=runs[i]['trace']
        assert test<.025
        t.check(a,text,steps,trace)
        for x,y in (('inp','inputs'),('out','outputs'),('padded','padded')):
            assert sum(q[x]for q in trace)==budget[y]
        messages,routes,bank=queries(a.code,i)
        tag=hx(sorted(bank))
        if tag not in readers:readers[tag]=choose.Decoder(bank)
        reader=readers[tag]
        if mode=='train':outputs=reader.greedy(r,messages,cap=CAP,budget=22528)
        else:outputs=runs[i]['outputs']
        assert set(outputs)==set(messages)
        stats=dict(n=len(messages),data=hx(messages),index=hx(routes),inputs=sum(x['tokens']for x in outputs.values()),outputs=sum(len(x['seq'])for x in outputs.values()))
        if mode=='train':
            runs.append(dict(test=test,trace=trace,budget=budget,read=stats,outputs=outputs))
        else:
            assert runs[i]['read']==stats and runs[i]['budget']==budget
            proposals={}
            for k,msg in messages.items():
                x=outputs[k];reader.check(tr,msg,x,CAP)
                res=gen.decoded(tr,x)
                assert lib.emit(lib.decode(res,bank))==res
                proposals[k]=dict(text=res,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            lines.append(dict(routes=routes,proposals=proposals))
        bills.append(dict(train=budget,ask=stats))
        distinct+=len(messages)
        print(mode,i,len(bank),len(messages),distinct,round(time.monotonic()-tic,2),flush=True)
    assert len(runs)==24 and len(readers)==6 and stamp==pins(a)
    if mode=='train':
        last=save(r,d/'final.safetensors')
        print('sealed',put(d/'sealed.json',dict(job=j,pins=stamp,config=vars(a),code=code,env=sha(d/'environment.json'),
            last=last,out=put(d/'results.json',runs),bills=bills,elapsed=time.monotonic()-tic)))
    else:
        tr.check()
        assert len(lines)==24 and z['bills']==bills
        loc=dest(a)
        print('verified',put(loc/'checked.json',dict(job=j,verifier=job,digest=sha(d/'sealed.json'),calls=put(loc/'calls.json',lines),
            elapsed=time.monotonic()-tic)))
        assert confirmed(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
