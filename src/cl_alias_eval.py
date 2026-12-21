"""No history, target or training data in score() or execute()."""
from cl_alias import *
from cl_address import softmax
from cl_signatures import bound,report
from cl_recovery import combine,difference,center
BOOK3=DESIGN['code3']
BOOK9=DESIGN['code9']
INDEX3=position(BOOK3)
INDEX9=position(BOOK9)
HOT=np.eye(3)[TABLE]
CALLS={'inv3':3,'hard3':3,'prob3':3,'corr3':3,'vote3':3,'inv9':9,'prob9':9,'hard9':9,
       'one_at_a_time':4,'activation12':12,'vote81':81,'fit81':81,'naive':0}
def tie(a):
    # Ties with discrete agreement use the first displayed position. Inversion on rounded arithmetic too.
    return np.round(a,9)
def correlate(a,book):
    return np.einsum('bfc,fjc->bj',center(a),np.eye(3)[book])
def activate(a,b,e):
    # Four calls. Exactly one slot uses e. The other slots always use b.
    ids=position(np.where(np.eye(4,dtype=bool),e,b))
    z=a[:,ids]
    return z[:,:,e]-z[:,:,b]
def score(z):
    assert z.ndim==3 and z.shape[1:]==(V,3)
    z=z.astype(np.float64);n=len(z)
    picks={}
    for j,book in enumerate((BOOK3,BOOK9)):
        index=position(book)
        key='code'+str(len(book));suf=str(len(book))
        obs=z[:,index]
        picks['inv'+suf]=estimate(key,obs)
        picks['prob'+suf]=estimate(key,softmax(obs))
        picks['hard'+suf]=estimate(key,np.eye(3)[obs.argmax(-1)])
        if j==0:
            picks['corr3']=correlate(obs,book)
            picks['vote3']=(obs.argmax(-1)[:,:,None]==book).sum(1)
    picks['one_at_a_time']=activate(z,0,1)
    picks['activation12']=sum(activate(z,j,(j+1)%3)for j in range(3))
    picks['fit81']=correlate(z,TABLE)
    picks['vote81']=(z.argmax(-1)[:,:,None]==TABLE).sum(1)
    picks['naive']=np.zeros((n,4))
    assert set(CALLS)==set(picks) and all(t.shape==(n,4)and np.isfinite(t).all()for t in picks.values())
    return {k:tie(t)for k,t in picks.items()}
def handlers(picks):
    return {name:TABLE.T[t.argmax(1)]for name,t in picks.items()}
def execute(a,f,picks):
    assert a.ndim==f.ndim==3 and a.shape[1:]==(V,3)and f.shape[1:]==(3,3)and len(a)==len(f)
    b=f[:,0,None,:]
    shifts=np.array([position((TABLE+i)%3)for i in (0,1,2)]).T
    t=a[:,shifts].reshape(-1,3,3)
    rot=combine(t).reshape(a.shape)
    two=difference(t[:,:2]).reshape(a.shape)
    cad=2*a-b
    direct=a.argmax(-1)
    return dict(direct=direct,rot=rot.argmax(2),two=two.argmax(2),cad=cad.argmax(2),**handlers(picks))
def measure(outputs,picks,active,fallback,col,usual):
    yt=TABLE.T[col]
    valid=(fallback.argmax(-1)==usual[:,None])
    direct=outputs['direct']
    constant=(np.ptp(direct,axis=1)==0)
    stale=(direct==usual[:,None]).all(1)
    projection=(direct[:,:,None]==TABLE[None]).all(1).any(1)
    rates={'constant':constant,'stale':stale,'any':projection,'old_only':valid[:,0],
           'ordinary':valid[:,0],'review':valid[:,2],'unrelated':valid[:,1],'fallback':valid.all(1)}
    for method,out in outputs.items():
        ok=out==yt
        all81=ok.all(1)
        stats={'F':all81,'J':valid[:,0]&all81,'action':ok.mean(1),
            'edit':ok[yt!=usual[:,None]].reshape(len(col),54).mean(1)}
        if method=='direct':stats['full']=all81&valid.all(1)
        if method in picks:
            key=picks[method].argmax(1)==col
            assert np.array_equal(all81,key)
            assert np.allclose(stats['action'],(1+2*key)/3)
        for name,z in stats.items():rates[method+'_'+name]=z
    assert np.all(rates['direct_F']<=rates['vote81_F'])and not (projection&constant).any()
    return rates
def simulate():
    r=np.random.default_rng(165)
    n=100;col=r.integers(4,size=n);u=r.integers(3,size=n)
    offset=r.normal(size=(n,1,3))*10+np.eye(3)[u][:,None]*1000
    x=offset+np.eye(3)[TABLE.T[col]]
    f=np.repeat(offset,3,1)
    assert np.all(x.argmax(2)==u[:,None])
    p=score(x);actions=execute(x,f,p);t=measure(actions,p,x,f,col,u)
    for rule in ('inv3','inv9','one_at_a_time','activation12','fit81','rot','two'):
        assert t[rule+'_F'].all(),rule
    assert np.all(p['vote81']==27)and t['stale'].all()
    assert (p['hard3'].argmax(1)==0).all()
    for scale in [0.,1.,30.,-1.]:
        x=r.normal(size=(n,81,3))*scale
        p=score(x);actions=execute(x,f,p)
        q=measure(actions,p,x,f,col,u)
        for k,pick in p.items():assert np.array_equal(q[k+'_F'],pick.argmax(1)==col)
    print('All decoder tests passed')
if __name__=='__main__':simulate()

