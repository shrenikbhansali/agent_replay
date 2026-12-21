"""428. Read only the approved programs of a single randomized run, train, then freeze all decisions."""
from board428 import ROOT,HERE,REPS,RATES,tags,get,read,write,sha,files,menu_path,NS,np,torch,design,margin,pick
from release428 import pub,label,approved
from structmodel import Server,variants,parameters,fit,numpy,propose
import sys,os,itertools,math,gc,time
ARMS=('hit','model','rules','noread')
MASKS=tuple(''.join(z)for z in itertools.product('01',repeat=3))
def sources():return files()+[ROOT/'src'/p for p in ('fit428.py','release428.py')]
def name(m,a,r,q):return f'duel428_{label(m,a,r,q)}'
def args(m,a,r,q):
    assert m in '71'and a in 'hm'and r in REPS and q in RATES
    return NS(m=m,a=a,draw=r,prop=q,iters=60,update='hit',arms=list(ARMS))
def visible(m,a,r,q,z):
    keep=approved(m,a,r,q,z)
    # On a failure use A, a public constant. Its log probability has zero weight in the objective.
    p={u:z['menu'][u][keep.get(u,'A')]for u in z['train']}
    y=np.array([float(u in keep)for u in z['train']])
    return p,y
def readout(d,b,v,scale):
    # Evaluate each part of the same joint update. h belongs to the rules.
    b.counts(b.b.total)
    with torch.no_grad():
        z,h,e=b.output(v,b.b.n,b.b.total,scale)
        x=numpy(z);t=numpy(h);g=numpy(e)if e is not None else np.zeros_like(x)
        w=scale[0]**.5*numpy(b.W@v['w'])if scale[0]else np.zeros_like(x)
    per={'W':w,'R':x-b.b.initial-w,'M':g}
    return per,t
def decide(b,d,per,h,use_all):
    val={}
    for tag in MASKS if use_all else ('111',):
        x=b.initial+sum(per[j]for i,j in zip(tag,'WRM')if i=='1')
        adj=h if tag[1]=='1'else b.primary
        val[tag]=pick(d,x,adj).tolist()
    z=b.initial+sum(per.values())
    return val,propose(b.u,z,h,b.n,b.total)
def one(model,d,z,r,q):
    from lmcore import make_run,now
    b=model.b;m=b.m;a=b.a
    cfg=args(m,a,r,q)
    t=now()
    f=make_run(name(m,a,r,q),cfg,sources())
    p,y=visible(m,a,r,q,z)
    tab={};allopts=variants()
    for arm in ARMS:
        scale=allopts[arm][1]
        v,hist=fit(model,p,y,scale,method='hit',steps=cfg.iters)
        theta=parameters(model,v,b.n,scale)
        per,h=readout(d,model,v,scale)
        options,full=decide(b,d,per,h,arm=='hit')
        if arm=='hit':assert not any(options['000'])
        w=f/(arm+'.npz')
        np.savez_compressed(w,**theta,trace=hist)
        actions=write(f/(arm+'.json'),dict(options=options,free=full))
        tab[arm]=dict(components=scale,state=sha(w),actions=actions,iters=len(hist),
            loss=float(hist[-1,0]),grad=float(hist[-1,1]),elapsed=round(now()-t,2))
        print('fit',m,a,r,q,arm,len(hist),round(float(hist[-1,0]),3),round(now()-t,1),flush=True)
        del theta,per,v
    record=dict(job=os.environ['SLURM_JOB_ID'],files=tags(a),menu=sha(menu_path(m,a)),input=sha(pub(m,a,r,q)),
        cert=b.cert,cfg=b.cfg,n=b.n,total=b.total,wins=int(y.sum()),models=tab,
        peak=round(torch.cuda.max_memory_allocated()/2**20,1),elapsed=round(now()-t,2))
    print('sealed',m,a,r,q,round(now()-t,2),write(f/'complete.json',record),flush=True)
def run(m,a,lo,hi):
    import time
    torch.set_num_threads(3)
    torch.manual_seed(428)
    z=get(m,a);model=Server(m,a);b=model.b
    assert b.cert==z['cert'] and b.u.names==z['train']+z['dev']
    d=design(b.u,z['menu'])
    assert not pick(d,b.initial,b.primary).any()
    print('setup',m,a,b.n,b.total,flush=True)
    for r in range(int(lo),int(hi)):
        for q in RATES:
            one(model,d,z,r,q)
    print('complete',m,a,lo,hi,flush=True)
if __name__=='__main__':run(*sys.argv[1:])

