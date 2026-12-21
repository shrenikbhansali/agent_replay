"""357. An integer message. The real-valued fits used to select it stay at the teacher."""
from practice import ROOT,OUT,archive,factors,adjoint,sums,read,write,sha,numpy,norms,files as prior
from practicecheck import locate
from types import SimpleNamespace as NS
import numpy as np,sys,time,os,torch
MASS=144.
BUDGETS=(1536,6144)
def scripts():return prior()+[ROOT/'src'/'practicecheck.py',ROOT/'src'/'discrete.py',ROOT/'notes'/'357_lists_pre.md']
def stem(m,a):return f'lists357_{m}_{a}'
def channels():
    return ['P_common','B_common','B_wr','B_w','B_r','B_m','B_sw','B_sr','B_sm','uniform','request','sampled']
def action(k):
    t,s=k.split('_')
    return t,'wrm'if s=='common'else s[-1]if s.startswith('s')else s
def budget(k,n):return n//3 if k.startswith('B_s')else n
def index(A,b,K):
    eta=MASS/K
    val=b.clone()-.5*eta*A.diag()
    seq=torch.empty((K,),device=A.device,dtype=torch.long)
    metrics=[]
    for sweep in range(3):
        for j in range(K):
            if sweep:
                val.add_(A.index_select(0,seq[j:j+1])[0],alpha=eta)
            pick=torch.argmax(val)
            seq[j]=pick
            val.add_(A.index_select(0,pick.view(1))[0],alpha=-eta)
        c=torch.bincount(seq,minlength=len(A)).double()*eta
        d=float(c@(A@c-2*b))
        assert abs(val-b+.5*eta*A.diag()+A@c).max()<1.e-6
        assert not sweep or d<=metrics[-1]+1.e-7
        metrics.append(d)
    return numpy(seq).astype(np.int16),metrics
def source(m,a):
    d,r=locate(m,a,'all')
    val=read(d/'verified.json')
    assert val['src']==sha(d/'complete.json')and val['code']==sha(ROOT/'src'/'practicecheck.py')
    return d,r
def rands(z,flow,n):
    w=np.asarray(flow)/sum(flow)
    assert len(w)==z.n
    counts=np.bincount(z.i)
    rr=1./counts[z.i];rr/=rr.sum()
    rng=np.random.default_rng(357+n)
    return {k:rng.choice(z.n,size=n,replace=True,p=p).astype(np.int16)
             for k,p in [('uniform',None),('request',rr),('sampled',w)]}
def run(m,a):
    from lmcore import make_run,now,meta
    torch.manual_seed(357);torch.set_num_threads(3)
    start=now();d=make_run(stem(m,a),NS(m=m,a=a),scripts())
    src,r=source(m,a);g,s,T,e,z,sig=archive(m,a,'cuda')
    assert sig==r['teacher']and e==read(src/'approved.json')and z.n<32768
    A=factors(g,s,z)
    b={k:adjoint(g,s,z,h.v)for k,h in T.items()}
    f=np.load(src/'flows.npz')['B_wrm']
    print('opened',m,a,z.n,round(now()-start,2),flush=True)
    base=d/'payload';base.mkdir();key=write(base/'approved.json',e)
    data={};progress={}
    for n in BUDGETS:
        random=rands(z,f,n)
        for k in channels():
            if k in random:u=random[k]
            else:
                label,which=action(k)
                u,history=index(sums(A,which),sums(b[label],which),budget(k,n))
                progress[str(n)+'_'+k]=history
                print('made',m,a,n,k,len(u),len(np.unique(u)),round(history[-1],5),round(now()-start,2),flush=True)
            assert np.min(u)>=0 and np.max(u)<z.n
            data[str(n)+'_'+k]=u
    p=base/'lists.npz'
    np.savez(p,**data)
    meta(d/'complete.json',dict(m=m,a=a,job=os.environ['SLURM_JOB_ID'],source=sha(src/'complete.json'),
       key=key,n=z.n,lists=sha(p),values=progress,elapsed=now()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',m,a,round(now()-start,2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
