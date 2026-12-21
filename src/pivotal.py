"""365. Test the next learner on approved workflows before releasing them for practice."""
from messagelm import ROOT,OUT,sha,read,write,args,scripts as common,expand,AREACODES,load,boards,text,locate,unpack
from graph_priority import outcomes
import sys,numpy as np,collections,time,hashlib
FIXED={'edge':96,'even':192,'tools':320}
POLICIES=tuple(FIXED)+('test',)
def scripts(x):
    return common(x)+[ROOT/'src'/k for k in ('pivotal.py','graph_priority.py')]+[ROOT/'notes'/'365_pivotal_pre.md']
def name(x):return f'pivotal365_{x.area}_{x.size}_{x.tag}_{x.seed}'
def dictionary(a):
    [p]=(ROOT/'runs').glob(f'lists357_7_{a}_*/payload/approved.json')
    arch=read(p)
    hits={u:dict(nodes=tuple((i,i)for i in ns),links=tuple(sorted(map(tuple,es))))for u,(ns,es)in arch.items()}
    items=expand(AREACODES[a],arch)
    return sha(p),hits,items
def draw(seed,hits,items):
    # Node comparison if both endpoints of the first slot coincide. Index 0 = tool.
    rng=np.random.default_rng(seed)
    lookup=[collections.defaultdict(list)for _ in (0,1)]
    for j,(u,p,q)in enumerate(items):
        k=int(p[0]!=p[1])
        assert k==int(q[0]!=q[1])
        lookup[k][u].append(j)
    tasks=list(hits);panels=[tasks[j]for j in rng.permutation(len(tasks))[:192]]
    gen=[]
    for q in range(4):
        held=set(panels[(q+1)*48:])
        choices=[]
        for src in lookup:
            eligible=[u for u in tasks if u not in held and u in src]
            z=[int(rng.choice(src[eligible[j]]))for j in rng.integers(0,len(eligible),384)]
            choices.append(z)
        gen.append(dict(probe=panels[q*48:(q+1)*48],rank=rng.permutation(384).tolist(),candidates=choices))
    return gen
def plan(b,count,pairs):
    ids=np.where(np.array(b['rank'])<count,*b['candidates']).tolist()
    row=[pairs[k]for k in ids]
    assert sum(i==j for u,(i,j),q in row)==count
    return ids,[dict(kind='pair',pairs=row[j:j+16],params=[[0.,0.,.5]]*16)for j in range(0,384,16)]
def probe(boards,hits,ids,pred):
    shots=unpack(boards,ids,pred,hits)
    tab=np.zeros((2,2),int)
    for u in ids:
        r=outcomes(boards[u],hits[u],shots[u])
        tab[r['nodes'],r['path']]+=1
    a,b=tab[0,1],tab[1,0]
    k=int(round(384*np.clip((a+2.)/(a+b+4.),.125,.875)))
    return k,tab.tolist()
def run(x):
    import torch
    from lmcore import make_run,now,meta
    from skill_prior import get_reader
    from device_eval import fast
    from teach_loop import train
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    assert x.tag in POLICIES and x.source=='7'
    t0=now();d=make_run(name(x),x,scripts(x))
    digest,hits,pairs=dictionary(x.area)
    choices=draw(x.seed,hits,pairs)
    area=AREACODES[x.area];db=load(area)
    tr=boards(area,'stream');dv=boards(area,'dev')
    devrequests=[text(area,db['dev',u],*ij)for u,ij in locate(dv,dv)]
    r=get_reader('olmo'+x.size,x.seed,d,3.e-5)
    r.check_suffix(devrequests[:3])
    gap=r.verify(r.encode(devrequests[:3]));r.reset()
    start=now();groups=[];hist=[]
    for i,b in enumerate(choices):
        ex={}
        if x.tag=='test':
            ids=b['probe']
            questions=[text(area,db['stream',u],*ij)for u,ij in locate(tr,ids,hits)]
            r.net.eval();answers=fast(r,questions,64)
            n,tab=probe(tr,hits,ids,answers)
            f=d/f'probe{i}.npy';np.save(f,answers)
            ex=dict(path=f.name,sha=sha(f),tab=tab,calls=len(answers))
        else:n=FIXED[x.tag]
        ids,batches=plan(b,n,pairs)
        print('release',i,x.tag,n,ex.get('tab'),r.counts,flush=True)
        if x.size=='13':r.net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        stats=train(x,r,db,dict(batches=batches))
        if x.size=='13':r.net.gradient_checkpointing_disable()
        groups.append(dict(ids=ids,quota=n,before=b,probe=ex,after=dict(r.counts)))
        hist.append(stats)
    finish=now()-start
    f=d/'plan.json';log=write(f,dict(archive=digest,n=len(pairs),groups=groups))
    f=d/'steps.npy';np.save(f,np.vstack(hist));r.save(d/'adapter')
    before=dict(r.counts)
    values=fast(r,devrequests,64)
    assert np.isfinite(values).all()and r.counts['steps']==96
    p=d/'dev.npy';np.save(p,values)
    meta(d/'complete.json',dict(name=name(x),plan=log,trace=sha(f),weights=sha(d/'adapter'/'adapter_model.safetensors'),gap=gap,
         scores=sha(p),before=before,counts=r.counts,n=len(values),train=finish,elapsed=now()-t0,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',name(x),r.counts,round(now()-t0,1))
if __name__=='__main__':run(args('7',*sys.argv[1:]))
