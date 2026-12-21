"""Which part of a rehearsal effect survives any additive change to name scores?"""
import sqlite3,sys,os,csv,itertools,collections,math,time
import numpy as np
import name914 as fit
from name914 import ROOT,Path,sha,hx,put,load,ARMS,src
from grade712 import write
from fit884 import sampling
OUT=ROOT/'results/program/915'
VIEW=np.array([1,-1,-1,1])
MIRROR=[1,0,3,2,5,4,6]
EPSILON=1e-7
def data(m,s):
    log,proofs=fit.access(m,s)
    p=src.loc(m,s);z=load(p)['meta'];keys=z['keys'];names=z['names']
    assert len(keys)==len(set(keys))==800 and len(names)==len(set(names))==50
    # Open previously checked responses only after all seven name-score panels.
    f=ROOT/'results/program'/('835'if s=='A'else'843')/m/'123';r=load(f/'checked.json')
    assert sha(f/'cases.csv')==r['files']['cases']
    assert r['history']=={v:obj['check']for v,obj in load(p)['models'].items()}
    proof=dict(inputs=sha(p),histories=proofs,ref=sha(f/'checked.json'))
    api={};info={};votes={};bits={};exact={}
    with (f/'cases.csv').open()as h:
        for row in csv.DictReader(h):
            name=row['api'];u=row['policy'];key=row['key']
            assert api.setdefault(key,name)==name
            ident=(int(row['start']),int(row['pair']))
            assert info.setdefault(name,ident)==ident
            assert bits.setdefault((u,name),int(row['sign']))==int(row['sign'])
            slot=u,key,row['view']
            assert slot not in votes
            votes[slot]=int(row['method']);exact[slot]=int(row['joint'])
    assert len(votes)==22400 and set(api)==set(keys)
    target=np.array([names.index(api[j])for j in keys])
    assert np.all(np.bincount(target)==16)
    sign=np.array([[bits[u,k]for k in names]for u in ARMS])
    assert np.all(sign==-sign[MIRROR])and not np.any(sign[-1])
    lab=[info[k]for k in names]
    assert np.array_equal(sign!=0,np.array([[p>=0 for a,p in lab]]*6+[[False]*50]))
    def scores(table):
        return np.array([[[table[u,j,v]for v in src.VIEWS]for j in keys]for u in ARMS],float)
    return log,proof,target,sign,lab,names,scores(votes),scores(exact)
def payload(x):
    z=x-x.max(1,keepdims=True);z=np.exp(z)
    return z/z.sum(1,keepdims=True)
def fit_prior(x):
    # Unique balanced-marginal information projection via damped Newton on the
    # strictly convex dual F(u) = sum_i logsumexp(x_i + u) - (n/c) sum_j u_j,
    # with zero-mean gauge sum(u) = 0.
    n,c=x.shape
    target=n/c
    u=np.zeros(c,dtype=np.float64)
    p=payload(x+u)
    if not (p.sum(0)>0).all():
        u=-(x-x.max(1,keepdims=True)).max(0)
        u-=u.mean()
    def obj(u_):
        z=x+u_
        m=z.max(1,keepdims=True)
        return float(np.sum(m[:,0]+np.log(np.exp(z-m).sum(1)))-target*u_.sum())
    f0=obj(u)
    ones=np.ones((c,c),dtype=np.float64)/c
    eye=np.eye(c,dtype=np.float64)
    for it in range(1,501):
        p=payload(x+u)
        col=p.sum(0)
        err=col-target
        if abs(err).max()<1e-11:break
        H=np.diag(col)-p.T@p+ones
        lam=1e-12
        du=None
        for _ in range(25):
            try:
                cand=np.linalg.solve(H+lam*eye,-err)
                cand-=cand.mean()
                if float(err@cand)<0:
                    du=cand;break
            except np.linalg.LinAlgError:
                pass
            lam=max(lam*10.,1e-8)
        if du is None:
            du=np.log(target/np.maximum(col,1e-300))
            du-=du.mean()
        slope=float(err@du)
        alpha=1.0
        while alpha>1e-12:
            u_new=u+alpha*du
            u_new-=u_new.mean()
            f_new=obj(u_new)
            if f_new<=f0+1e-4*alpha*slope:
                u=u_new;f0=f_new;break
            alpha*=0.5
        else:
            break
    p=payload(x+u)
    err=p.sum(0)-target
    assert abs(err).max()<1e-7 and abs(p.sum(1)-1).max()<1e-10 and abs(u.mean())<1e-10
    return p,u,it,float(abs(err).max())
def normalize(x,dim):
    return x-x.mean(dim,keepdims=True)
def offsets(a):
    # a is [fit,example,display,class]. Center on the original class axis first.
    c=normalize(a,-1)
    means=normalize(c.mean(1,keepdims=True),2)
    twin=(means-means[MIRROR])*.5
    assert np.max(np.abs(means.mean(-1)))<1e-9
    assert np.max(np.abs(means.mean(2)))<1e-9
    assert np.max(np.abs(twin+twin[MIRROR]))<1e-9
    return means,twin
def separate(x):
    # Log odds on all tasks. Inputs sorted by first label, ties retained.
    n=x.shape[-1]
    y=x.reshape(n,-1,n);w=y.shape[1]
    self_=np.diagonal(y,axis1=0,axis2=2).T
    mx=self_[:,None,:]-y.transpose(0,2,1)
    d=mx[:,:,:,None]+mx.transpose(1,0,2)[:,:,None,:]
    assert d.shape==(n,n,w,w)
    assert np.array_equal(d,d.transpose(1,0,3,2))
    return d
def measure(d):
    axes=(-1,-2)
    return dict(loss=np.logaddexp(0.,-d).mean(axes),accuracy=((d>EPSILON)+.5*(abs(d)<=EPSILON)).mean(axes),
                tie=(abs(d)<=EPSILON).mean(axes),exact_tie=(d==0).mean(axes),mean_margin=d.mean(axes))
def check_independent(x,d,aa,bb):
    w=len(x)//x.shape[-1]
    # Independent enumeration of the 256 assignments, from four original log scores.
    left=x[w*aa:w*(aa+1)];right=x[w*bb:w*(bb+1)]
    z=np.array([[(t[aa]+u[bb])-(t[bb]+u[aa])for u in right]for t in left])
    assert np.max(np.abs(z-d[aa,bb]))<1e-8 and z.shape==(w,w)
    p=[]
    for row in z:
        for a in row:p.append((math.log1p(math.exp(-abs(a)))+max(0.,-a)))
    assert abs(np.mean(p)-np.logaddexp(0.,-d[aa,bb]).mean())<1e-8
def energy(x,scale):
    out=[]
    for i in range(3):
        gap=x[2*i]-x[2*i+1]
        for variant,g in [('total',gap),('interaction',normalize(gap,1))]:
            for d in range(5):
                z=g if d==4 else g[:,d:d+1,:]
                grand=z.mean((0,2),keepdims=True)
                row=z.mean(-1,keepdims=True)-grand
                column=z.mean(0,keepdims=True)-grand
                resid=z-grand-row-column
                norm=lambda a:float(np.mean(a*a))
                a,c,r,t,u=map(norm,[grand,row,column,resid,z])
                assert abs(a+c+r+t-u)<1e-8
                out.append(dict(rep=i+1,variant=variant,view='all'if d==4 else src.VIEWS[d],scale=scale,
                    grand=a,row=c,column=r,residual=t,square=u,row_column=(a+c+r)/u if u else'',
                    column_after_row=r/(t+r)if r+t else''))
    return out
def relation(a,ix,labs,sign,db):
    p=np.array([i for i,(j,k)in enumerate(labs)if k>=0])
    b=[i for i,(j,k)in enumerate(labs)if j==3]
    assert (len(p),len(b))==(36,13)
    panel=collections.defaultdict(lambda:np.zeros((6,4,50)))
    for u,v in itertools.product(range(6),range(4)):
        x=a[u,ix,v];d=separate(x);stats=measure(d)
        # Offset invariance on real task scores.
        t=np.arange(len(x))[:,None]/len(x)+np.arange(50)[None,:]/7
        assert np.max(np.abs(separate(x+t)-d))<1e-8
        # Every source, rotating an incoming reference. All 256 item pairs.
        for j,c in enumerate(p):check_independent(x,d,c,b[(j+u*4+v)%len(b)])
        for c in p:
            same=[k for k in p if k!=c and sign[u,k]==sign[u,c]]
            opp=[k for k in p if sign[u,k]!=sign[u,c]]
            assert (len(same),len(opp))==(17,18)
            for g,comparators in [('arrivals',b),('same',same),('opposite',opp)]:
                for k,data0 in stats.items():
                    panel[g,k][u,v,c]=float(data0[c,comparators].mean())
    return panel
def summary(db,rows,sign,labs,names):
    srcs=[i for i,(j,t)in enumerate(labs)if t>=0]
    partners=collections.defaultdict(list)
    for i in srcs:partners[labs[i]].append(i)
    labels=sorted(partners);assert len(labels)==18 and all(len(t)==2 for t in partners.values())
    keys=sorted(rows)
    z=np.stack([rows[k]for k in keys],axis=-1)
    mask=sign[:6,None,:,None]*VIEW[None,:,None,None]
    y=np.stack([np.sum(z*(mask==j),1)/2 for j in [1,-1]],axis=2)
    assert y.shape==(6,50,2,len(keys))
    for u,h in enumerate(ARMS[:6]):
        for c in srcs:
            for v in range(2):
                db['sources'].append(dict(arm=h,source=names[c],at=labs[c][0],pair=labs[c][1],
                    familiar=1-v,**{g+'_'+k:float(y[u,c,v,j])for j,(g,k)in enumerate(keys)}))
    draws=sampling(labels)
    for rep,sub in dict(pool=slice(6),rep1=slice(2),rep2=slice(2,4),rep3=slice(4,6)).items():
        unit=np.stack([y[sub,partners[k]].mean((0,1))for k in labels])
        assert unit.shape==(18,2,len(keys))
        mu=unit.mean(0);assert np.max(abs(mu-y[sub,srcs].mean((0,1))))<1e-10
        sim=(draws@unit.reshape(18,-1)).reshape(-1,2,len(keys))
        for j,(g,k)in enumerate(keys):
            inv=k=='loss'
            factor=-1 if inv else 1
            delta=factor*(mu[0,j]-mu[1,j])
            if g=='opposite':assert abs(delta)<1e-10
            lo,hi=np.quantile(factor*(sim[:,0,j]-sim[:,1,j]),[.025,.975])
            db['effects'].append(dict(rep=rep,family=g,metric=k,familiar=mu[0,j],conflict=mu[1,j],
                sign=factor,value=delta,lo=lo,hi=hi,
                positive=int((factor*(unit[:,0,j]-unit[:,1,j])>EPSILON).sum())))
    assert np.all(abs(y[:,srcs])<1e6)
def grading(x,target,greedy,exact,sign,lab,names,db):
    ix=np.argsort(target,kind='stable')
    assert np.array_equal(target[ix],np.repeat(np.arange(50),16))
    diagnostics=relation(x,ix,lab,sign,db)
    db['energy']=energy(x,'nats')
    base,twin=offsets(x)
    news=np.empty_like(x)
    for j,h in enumerate(ARMS):
        for v,c in enumerate(src.VIEWS):
            raw=x[j,:,v]
            prob,shift,n,res=fit_prior(raw)
            check=payload(raw+shift)
            assert np.max(abs(prob-check))<1e-10
            news[j,:,v]=raw+shift
            # Independent transformation with arbitrary class and prompt constants.
            osc=np.cos(np.arange(50))[None,:]+np.sin(np.arange(len(raw)))[:,None]
            assert np.max(abs(fit_prior(raw+osc)[0]-prob))<1e-7
            db['factors'].append(dict(arm=h,display=c,steps=n,residual=res,
                **{'k'+str(i):item for i,item in enumerate(shift)}))
    measures={'raw':x,'mean':x-base,'prior':news,'twin':x-twin}
    ty=target[None,:,None]
    metric=dict(greedy=greedy,exact=exact,mass=np.exp(x).sum(-1))
    for name,value in measures.items():
        pred=value.argmax(-1);score=1.*(pred==ty)
        if name!='raw':
            metric[name+'_won']=score*(1-metric['raw'])
            metric[name+'_lost']=(1-score)*metric['raw']
            metric[name+'_switch']=(pred!=measures['raw'].argmax(-1))*1.
            assert np.allclose(score-metric['raw'],metric[name+'_won']-metric[name+'_lost'])
        metric[name]=score
        for i,h in enumerate(ARMS):
            for j,c in enumerate(src.VIEWS):
                counts=np.bincount(pred[i,:,j],minlength=50)
                db['counts'].append(dict(arm=h,display=c,rule=name,correct=int(score[i,:,j].sum()),
                    **{'k'+str(k):int(n)for k,n in enumerate(counts)}))
    for key,vals in metric.items():
        arr=vals[:,ix].reshape(7,50,16,4).mean(2).transpose(0,2,1)
        diagnostics['top',key]=arr[:6]
        for pop,which in [('all',np.arange(50)),('paired',np.nonzero(sign[0])[0]),
                        ('arrivals',[c for c,(j,_)in enumerate(lab)if j==3])]:
            for j,h in enumerate(ARMS):
                a=arr[j][:,which].mean(1)
                db['operating'].append(dict(pop=pop,arm=h,metric=key,mean=float(a.mean()),**dict(zip(src.VIEWS,a,strict=True))))
    summary(db,diagnostics,sign,lab,names)
    cells={(r['family'],r['metric']):r for r in db['effects']if r['rep']=='pool'}
    pg=cells['arrivals','loss'];gg=cells['top','exact']
    mask=(sign[:6,target][:,:,None]*VIEW[None,None,:])
    for k,value in [('exact',exact),('raw',metric['raw'])]:
        for h,key in [(1,'familiar'),(-1,'conflict')]:
            assert abs(cells['top',k][key]-value[:6][mask==h].mean())<1e-12
    for k in ['mean','prior','twin']:
        for j in ['familiar','conflict','value']:
            assert abs(cells['top',k][j]-cells['top','raw'][j]-cells['top',k+'_won'][j]+cells['top',k+'_lost'][j])<1e-10
    return pg,gg
def test():
    rng=np.random.default_rng(321915)
    x=rng.normal(0,1,(800,50))
    ref=separate(x)
    for alpha in (1.,12.):
        z=x+rng.normal(0,alpha,(800,1))+rng.normal(0,alpha,(1,50))
        assert np.max(abs(separate(z)-ref))<1e-9
        assert np.max(abs(fit_prior(z)[0]-fit_prior(x)[0]))<1e-7
    # Verify exact agreement with iterative scaling (Sinkhorn) and sharp-scale stability.
    u_sink=np.zeros(50)
    for _ in range(5000):
        ps=payload(x+u_sink);col=ps.sum(0)
        if abs(col-16.).max()<1e-11:break
        u_sink+=np.log(16./col);u_sink-=u_sink.mean()
    pn,un,_,_=fit_prior(x)
    assert np.max(abs(pn-ps))<1e-10 and np.max(abs(un-u_sink))<1e-9
    psharp,_,_,_=fit_prior(x*15.)
    assert abs(psharp.sum(0)-16.).max()<1e-9
    # Blocked paired skills. The learned boost should improve separation when
    # familiar and reverse it in conflict. Controls are at the origin.
    target=np.repeat(np.arange(50),16)
    labs=[(min(2,j//12),j//2)if j<36 else(2,-1)if j==36 else(3,-1)for j in range(50)]
    sign=np.zeros((7,50),int)
    sign[:6,:36]=np.outer([1,-1]*3,[1,-1]*18)
    data=np.zeros((7,800,4,50))
    for j,t in enumerate(target):data[:,j,:,t]=sign[:,t,None]*VIEW
    np.testing.assert_allclose(measure(separate(data[0,:,0]))['loss'][0,37],np.logaddexp(0.,-1))
    db=collections.defaultdict(list);y=np.zeros(data.shape[:3])
    p,g=grading(data,target,y,y,sign,labs,list(range(50)),db)
    assert abs(p['value']-1)<1e-10 and abs(p['lo']-1)<1e-10
    assert abs(g['value'])<1e-10
    for row in db['effects']:
        if row['family']=='same'and row['metric']=='loss':assert abs(row['value']-2)<1e-10
        if row['family']=='arrivals'and row['metric']=='accuracy':assert abs(row['value']-1)<1e-10
    # A pure offset changes the argmax without changing the conditional assignment.
    v=np.zeros_like(data);v[:6]=sign[:6,None,None,:]*VIEW[None,None,:,None]
    assert measure(separate(v[0,:,0]))['loss'][0,37]==np.log(2)
    assert np.max(abs(v-offsets(v)[0]))<1e-10
    print('verified planted',sha(Path(__file__)),p)
def run(m,s):
    x,proof,target,sign,labs,names,greedy,exact=data(m,s)
    db=collections.defaultdict(list)
    p,g=grading(x,target,greedy,exact,sign,labs,names,db)
    out=OUT/(m+s);out.mkdir(parents=True,exist_ok=False)
    files={k:write(out/(k+'.csv'),d)for k,d in db.items()}
    print('verified',p,g,put(out/'checked.json',dict(model=m,s=s,ref=proof,files=files,keys=names,job=os.environ['SLURM_JOB_ID'],
        primary=float(p['value']),code=sha(Path(__file__)))))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test()
    else:run(*sys.argv[1:])
