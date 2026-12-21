"""333. Reconstruct every saved update from the actual slot coefficients and check primal stationarity."""
from graphone import name,public,origin,files,changes,ROOT,OUT,read,write,sha,target,part,AREACODES,K,signature,lottery,ht
from collections import defaultdict
from pathlib import Path
import time,numpy as np,os,sys
def runrecord(m,a):
    d,=[d for d in (ROOT/'runs').glob(name(m,a)+'_*')if(d/'complete.json').exists()]
    h=read(d/'hashes.json');z=read(d/'complete.json')
    for p in files():assert sha(p)==h[p.name]==sha(d/'code'/p.name)
    assert z['m']==m and z['a']==a and z['source']==sha(origin(m,a).with_suffix('.json'))
    assert z['oracle']==sha(part(AREACODES[a],'stream','y'))
    def data(k):
        p=d/(k+'.npz');assert sha(p)==z['files'][k]
        with np.load(p,allow_pickle=False)as x:return dict(x.items())
    return d,z,data('attempts'),data('decisions'),data('coeff')
def local(D,v,n):
    """Explicit entries of the shared table and every episode read, with matching slot addresses only."""
    a,b,c=np.where(D['ids']>=0)
    addr=D['ids'][a,b,c]
    ix=np.argsort(addr,kind='stable')
    t=np.flatnonzero(np.diff(addr[ix]))+1
    val=D['weight'][a,c]
    shared=np.zeros_like(v)
    ep=np.zeros_like(v)
    for r in np.split(ix,t):
        i=a[r];j=b[r];w=val[r]
        ks,ic=np.unique(i,return_inverse=True);l=int((ks<n).sum())
        L=int((i<n).sum())
        if not L:continue
        assert np.all(i[:L]<n)and np.all(i[L:]>=n)
        local=np.zeros((l,v.shape[-1]))
        np.add.at(local,ic[:L],v[i[:L],j[:L]]*w[:L,None])
        shared[i,j]+=local.sum(0)*w[:,None]
        reads=D['gram'][np.ix_(ks,ks[:l])]@local
        ep[i,j]+=reads[ic]*w[:,None]
    return shared,ep
def act(y,sizes):
    return np.where(np.arange(y.shape[1])[None,:]<sizes[:,None],y,-np.inf).argmax(1)
def check(m,a):
    tic=time.monotonic()
    d,z,log,pred,w=runrecord(m,a)
    b,D=public(m,a)
    Y=target(b,'stream')[0];n=len(Y);dims=D['counts'];nt=len(dims)
    valid=np.arange(K)[None,:]<dims[:,None]
    t=[];records={};seals={}
    for name,cfg in z['results'].items():
        f=d/(name+'_commit.json');assert cfg['seal']==sha(f)and cfg['upper']>=cfg['lower']-1.e-7
        for tag,s in read(f).items():assert s==signature(log[tag])
        for k,r in cfg['reports'].items():
            if k.endswith('_all'):assert r['excess']==[0.]and r['hits']==[int(Y.sum())]
            else:
                p=log[k+'_p'];x=log[k+'_a'];y=log[k+'_r']
                assert np.array_equal(p>0.,valid[:n])and np.array_equal(x,lottery(p,z['nroll']))
                assert np.array_equal(y,Y[np.arange(n),x])and r['hits']==y.sum(1).tolist()
            t.append(k);records[k]=name,cfg['scale']
    g=len(t);assert g==68
    delta=np.stack([w[k+'_d']for k in t],2)
    assert abs(delta.sum(1)).max()<1.e-8
    rates={k:np.array([records[j][1][k]for j in t])for k in 'wrgm'}
    print('logged',m,a,len(b['train']),g,round(time.monotonic()-tic,2),flush=True)
    X=np.zeros((nt,K,g));X[:n]=delta
    global0,epi=local(D,X,n)
    parts={'g':global0*rates['g'],'m':epi*rates['m']}
    for label,F in [('w',D['H']),('r',D['clauses'])]:
        feat=F.reshape(nt*K,-1).astype(float)
        param=(feat[:n*K].T@delta.reshape(n*K,g))*rates[label]
        if label=='w':
            for j,k in enumerate(t):
                if rates['w'][j]:
                    no,yes=w[k+'_w'];old=D['wt'].astype(float)
                    assert abs(param[:,j]-(yes-no)).max()<1.e-9 and abs(yes+no-old.sum(0)).max()<1.e-9
        parts[label]=(feat@param).reshape(nt,K,g)
    base=D['prior'][:,:,None]*np.array([int(records[k][0]!='zero')for k in t])
    scores=base+sum(parts.values())
    gap=0.;diff=0.
    assert np.array_equal(pred['prior'],D['prior'][n:].argmax(1))
    for j,k in enumerate(t):
        name,lr=records[k]
        if k.endswith('_all'):
            label=Y
            for role,val in parts.items():
                ref=scores[n:,:,j]-val[n:,:,j]
                ans=pred[name+'_drop_'+role][0]
                assert np.max(ref[np.arange(nt-n),act(ref,dims[n:])]-ref[np.arange(nt-n),ans])<1.e-8
        else:
            f=log[k+'_offset'];c=float(f)if f.ndim==0 else f
            label=ht(log[k+'_p'],log[k+'_a'][:1],log[k+'_r'][:1],c)[:,:,0]
        v=np.exp(D['prior'][:n]*(0. if name=='equal'else 8.))*valid[:n]
        p=.9*v/v.sum(1,keepdims=True)+.1*valid[:n]/dims[:n,None]
        resid=label-scores[:n,:,j]
        rhs=K*p*(resid-(p*resid).sum(1,keepdims=True))
        gap=max(gap,float(abs(rhs-delta[:,:,j]).max()))
        diff=max(diff,float(abs(scores[n:,:,j]-w[k+'_s']).max()))
        assert gap<1.e-6 and diff<1.e-7,(k,gap,diff)
        assert np.array_equal(pred[k][0],act(scores[n:,:,j],dims[n:]))
    for key,v in pred.items():assert np.all(v>=0)and np.all(v<dims[n:])
    v=dict(done=sha(d/'complete.json'),check=sha(Path(__file__)),elapsed=time.monotonic()-tic,job=os.environ['SLURM_JOB_ID'],stationarity=gap,values=diff)
    assert not (d/'review.json').exists()
    print('verified',d.name,round(v['elapsed'],2),gap,diff,write(d/'review.json',v),flush=True)
if __name__=='__main__':check(*sys.argv[1:])

