"""336. CPU replay from a public menu, serialized program coefficients, output weights and episodic writes."""
from structmodel import ROOT,OUT,stem,public,sources,sha,name,read,write,positions,logprob,truth,propose,variants
from pathlib import Path
import os,sys,numpy as np,torch,time
def location(m,a,tag):
    d,=[s for s in (ROOT/'runs').glob(name(m,a,tag)+'_*')if(s/'complete.json').exists()]
    return d
def state(d,row,rec):
    f=d/(row+'_state'+str(rec['idx'])+'.npz')
    assert sha(f)==rec['state']
    with np.load(f,allow_pickle=False)as z:return dict(z.items())
def recover(b,theta,n,scale,high=None):
    w,r,g,t,m=scale
    if high is None:high=b.total
    end=b.u.limit[high]
    h=b.primary.copy();cost=0.
    X=b.initial[:end].copy()
    if w:
        no,yes=theta['w'];diff=yes-no
        assert abs(no+yes-b.wt.astype(float).sum(0)).max()<1.e-9
        for j in range(0,end,2048):
            z=slice(j,min(j+2048,end))
            X[z]+=b.H[z].astype(float)@diff
        cost+=b.cfg['w']*(diff@diff)/w
    if r:
        for j,f in enumerate(['nodes','edges']):
            val=theta['r'+str(j)]
            mask=b.role[:end]==(1+j)
            X[mask]+=b.T[f][:mask.sum()].astype(float)@val
            cost+=b.cfg[f]*(val@val)/r
    if g:
        val=theta['g']
        X+=val[b.ID[:end]]
        cost+=val@val/g
    if t:
        h+=theta['t']
        cost+=theta['t']@theta['t']/t
    add=np.zeros_like(X)
    if m:
        vals=theta['m']
        S=b.T['gram'][:high,:n].copy()
        S[np.arange(n),np.arange(n)]+=b.jitter
        full=S@vals
        cost+=np.sum(vals*full[:n])/m
        add=full[b.row[:end],b.ID[:end]]
    return X,add,h,cost*.5
def probability(A,x,h):
    return logprob(A,torch.tensor(x),torch.tensor(h))[0].numpy()
def measure(score,y,k):
    if k=='hit':return -np.dot(y,score)
    if k=='raw':return np.dot(1.-2.*y,score)
    assert k=='bit'
    return -np.where(y>0.,score,np.log1p(-.9999*np.exp(score))).sum()
def audit(m,a,tag):
    torch.set_num_threads(3)
    tick=time.monotonic()
    d=location(m,a,tag);info=read(d/'complete.json')
    sig=read(d/'hashes.json');cfg=read(d/'args.json')
    assert m==info['m']==cfg['m']and a==info['a']==cfg['a']and tag==info['tag']==cfg['tag']
    assert sha(stem(a).with_suffix('.json'))==info['meta']
    for p in sources():assert sha(p)==sig[p.name]==sha(d/'code'/p.name)
    b=public(m,a)
    assert all(abs(b.cfg[k]-info['cfg'][k])<1.e-5 for k in b.cfg)and b.cert==info['base']
    assert list(info['cases'])==cfg['choices']
    report={}
    for key,c in info['cases'].items():
        k,scale,other=c['config']
        ref=variants()[key];assert (k,tuple(scale),other)==ref
        last=b.initial;h=b.primary
        lo=0;past={};bits=[];gap=0.;roll=[];versions=[]
        for j,(n,row)in enumerate(zip(b.prefix,c['stages'])):
            assert (lo,n,j)==(row['start'],row['end'],row['idx'])
            p=d/(key+'_plan'+str(j)+'.json')
            assert row['plan']==sha(p)
            action=read(p)
            assert action==propose(b.u,last,h,lo,n)
            y=truth(b.z,action,'stream')
            assert row['n']==len(y)==n-lo and np.array_equal(y,row['log'])and y.sum()==row['passed']
            pre=positions(b.u,lo,n,action,'cpu')
            p0=probability(pre,last,h)
            assert np.isfinite(p0).all()and np.max(p0)<1.e-7
            roll.append(dict(hits=int(y.sum()),size=len(y),nll=float(measure(p0,y,'bit')),brier=float(((np.exp(p0)-y)**2).sum()),expected=float(np.exp(p0).sum())))
            past.update(action);bits.extend(y)
            t=state(d,key,row)
            hist=t['trace']
            assert np.isfinite(hist).all()and 1<=len(hist)<=155 and hist[-1,0]<=hist[0,0]+1.e-5
            hi=b.prefix[j+1]if j<3 else b.total
            x,e,h,reg=recover(b,t,n,scale,hi)
            A=positions(b.u,0,n,past,'cpu')
            yy=np.array(bits)
            last=x+e
            l=measure(probability(A,last,h),yy,k)
            f=measure(probability(A,x,h),yy,k)*other if other and scale[-1]else 0.
            err=max(abs(a0-z0)for a0,z0 in zip([l+f+reg,l,f,reg],hist[-1,[0,2,3,4]]))
            gap=max(gap,float(err));assert gap<1.e-5,(key,j,hist[-1],err)
            versions.append(dict(iters=len(hist),loss=float(hist[-1,0]),gradient=float(hist[-1,1])))
            lo=n
        assert len(past)==lo==len(bits)==b.n
        file=d/(key+'_plandev.json')
        assert sha(file)==c['dev']and read(file)==propose(b.u,last,h,b.n,b.total)
        report[key]=dict(error=gap,phases=roll,versions=versions)
        print('verified',m,a,tag,key,sum(bits),gap,round(time.monotonic()-tick,1),flush=True)
    path=d/'verified.json';assert not path.exists()
    print('verified set',m,a,tag,write(path,dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),source=sha(d/'complete.json'),stats=report)),flush=True)
if __name__=='__main__':audit(*sys.argv[1:])

