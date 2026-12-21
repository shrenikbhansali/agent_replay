"""Two observations suffice for one new fallback, with an unknown response to each key."""
import numpy as np
from cl_transport import *
NEW_ARMS=('anchor','blankdiff','ratio','harddiff')

def project_face(x,mask):
    # Row-wise Euclidean projection onto the simplex restricted to the indicated symbols.
    assert np.all(mask.any(-1))and x.shape==mask.shape
    u=np.sort(np.where(mask,x,-np.inf),axis=1)[:,::-1]
    t=((np.cumsum(u,axis=1)-1)/np.arange(1,1+x.shape[1])).max(1,keepdims=True)
    p=np.where(mask,np.maximum(x-t,0.),0.)
    assert np.max(abs(p.sum(-1)-1.))<1e-10
    return p
def unanimous(rows,log):
    out=[]
    for x in rows:
        y=log[x['index']][1]
        text=x['text']
        out.append(substitute(inspect_prompt(text),[y]*4)if x['donor']>=0 else text)
    return out
def evaluate_targets(rows,log,unanimous,original,blank):
    a=np.array([log[x['index']][1]for x in rows])
    valid=np.array([x['donor']>=0 for x in rows])
    default=np.eye(3)[a]
    shown=np.array([x['payload']for x in rows])
    support=(default+np.eye(3)[shown].sum(1))>0
    support[~valid]=default[~valid]>0
    d=default+original-unanimous
    main=project_face(d,support)
    free=project_face(default+original-blank,support)
    lp=np.log(.97*default+.01)+np.log(original.clip(1e-100))-np.log(unanimous.clip(1e-100))
    ratio=softmax(np.where(support,lp,-np.inf))
    hard=np.where((original.argmax(1)!=unanimous.argmax(1))[:,None],np.eye(3)[original.argmax(1)],default)
    out=dict(anchor=main,blankdiff=free,ratio=ratio,harddiff=hard)
    violation=distance(d,support)
    diff=.5*abs(main-d).sum(-1)
    assert np.max(abs(violation-diff))<1e-9
    for key,v in out.items():
        v[~valid]=default[~valid]
        assert v.min()>=-1e-10 and np.max(abs(v.sum(1)-1))<1e-10
    return out,dict(violation=violation,raw=d,unanimous=unanimous,valid=valid,mask=support)

def distance(d,mask):
    # Half-L1 distance to the allowed probability simplex on the fixed-sum hyperplane.
    return np.maximum(np.maximum(-d,0).sum(-1),np.where(mask,0.,np.maximum(d,0.)).sum(-1))

def checks():
    rng=np.random.default_rng(98138);n=1024
    cases=0;gain=0.;resid=0.
    for a in [2,3,4,5,8,12,27]:
        for width in [1,2,5,8,15,30]:
            u=rng.normal(size=(n,a));v=rng.normal(size=(n,a))
            u+=(1-u.sum(1,keepdims=True))/a;v+=(1-v.sum(1,keepdims=True))/a
            mask=rng.random(u.shape)<.5
            mask[np.arange(n),rng.integers(0,a,n)]=True
            p=project_face(u,mask);g=project_face(v,mask)
            gap=abs(p-g).sum(1)-abs(u-v).sum(1)
            assert gap.max()<1e-10
            assert np.max(abs(distance(u,mask)-abs(u-p).sum(1)/2))<1e-10
            gain=max(gain,gap.max())
            # Random additive reader, arbitrary numbers of keys, nonuniform previous fallback.
            latent=rng.dirichlet(np.ones(width+a),size=n)
            b=latent[:,:a];q=latent[:,a:]
            z=rng.integers(0,a,size=(n,width));y=rng.integers(0,a,size=n)
            iso=np.eye(a)[y];hot=np.eye(a)[z]
            response=(hot*q[:,:,None]).sum(1)
            old=response+b;ref=iso*q.sum(1,keepdims=True)+b
            want=response+iso*b.sum(1,keepdims=True)
            face=(hot.sum(1)+iso)>0
            calc=project_face(iso+old-ref,face)
            err=abs(calc-want).max()
            assert err<1e-10;resid=max(resid,err)
            # Adversarial perturbations. Bounded error per conditional response.
            e=rng.random((n,1))*.33
            err1=rng.dirichlet(np.ones(a),size=n)
            err2=rng.dirichlet(np.ones(a),size=n)
            obs=project_face(iso+(1-e)*(old-ref)+e*(err1-err2),face)
            assert (abs(obs-want).sum(1)/2<=2*e[:,0]+1e-10).all()
            cases+=n
    for eps in np.linspace(0,.25,501):
        center=np.array([.25,.75])
        m=np.array([.5-2*eps,.5+2*eps])
        cond=(1-m[:,None])/2+m[:,None]*np.array([0.,1.])
        assert np.max(abs(cond-center))<=eps+1e-10 and cond.min()>=0 and cond.max()<=1.
        assert abs((m[1]-m[0])/2-2*eps)<1e-10
    print('max l1 excess',gain,'numerical error',resid,'readers',cases,'binary witnesses',501)
    for ds in DSETS:
        for seed in SEEDS:
            h,rows=schedule(ds,seed)
            query=unanimous(rows,h)
            assert len(query)==len(rows)
            for x,v in zip(rows,query):
                k=inspect_prompt(v)
                if x['donor']>=0:
                    assert k[1]==inspect_prompt(x['text'])[1]and k[2]==[h[x['index']][1]]*4
            trial=[rng.dirichlet(np.ones(3),size=len(rows))for j in range(3)]
            results,j=evaluate_targets(rows,h,*trial)
            assert set(results)==set(NEW_ARMS)
            print(ds,seed,len(query),fp(query))
    print('verified')
if __name__=='__main__':checks()
