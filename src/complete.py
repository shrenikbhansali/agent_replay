"""Check the fractional matching, centering and rounding constructions of note 48."""
from stats_io import *
import local_game as lg
import menu
from scipy.optimize import linprog
import itertools


def centered(f,r,c):
    a=np.einsum('i,ijk->jk',r,f)
    b=np.einsum('j,ijk->ik',c,f)
    return f-a[None,:,:]-b[:,None,:]+c@a


def transpose_centered(y,r,c):
    return (y-r[:,None,None]*y.sum(0)[None,:,:]-c[None,:,None]*y.sum(1)[:,None,:]+
             np.outer(r,c)[:,:,None]*y.sum((0,1)))


def valid(y,r,c):
    assert np.max(abs(y.sum(0)))<1e-8 and np.max(abs(y.sum(1)))<1e-8
    v=np.linalg.norm(y,axis=2)
    a,b=r-v.sum(1),c-v.sum(0)
    assert a.min()>-1e-7 and b.min()>-1e-7
    if a.sum()>1e-10:v+=np.outer(a,b)/a.sum()
    assert max(np.max(abs(v.sum(1)-r)),np.max(abs(v.sum(0)-c)))<1e-8
    e=np.divide((y*y).sum(2),v,out=np.zeros_like(v),where=v>0)
    assert np.max(e.sum(0)-c)<1e-7 and np.max(e.sum(1)-r)<1e-7
    return v


def coupling(a,b):
    A=menu.pair_channel(np.ones((len(a),len(b)),bool))
    def solve(reward):
        lp=linprog(-reward.ravel(),A_eq=A,b_eq=np.r_[a,b]/2,bounds=(0.,None),method='highs')
        assert lp.success
        return -lp.fun,lp.x.reshape(reward.shape)
    return solve


def sample(rng,h,w,k):
    # Generate interior laws with common margins and zero-sum circulations.
    r=rng.dirichlet(np.full(h,1.5));c=rng.dirichlet(np.full(w,1.5))
    pick=coupling(r,c)
    v=np.stack([.04*np.outer(r,c)+.96*pick(rng.normal(size=(h,w)))[1] for j in range(k)],axis=2)
    y=transpose_centered(v*rng.normal(size=v.shape),r,c)
    diag=((y*y)/v).sum(2)
    y/=max(np.max(diag.sum(0)/c),np.max(diag.sum(1)/r))**.5
    x=np.sqrt(rng.dirichlet(np.ones(k)))
    f=rng.normal(size=y.shape)+np.sign(y)
    return r,c,v,y,x,f


def verify_moment(r,c,v,y,x,f,gamma=2/3):
    # Exact integration over threshold rectangles for all acceptance denominators.
    g=centered(f,r,c)
    k=len(x)
    assert abs((x*(g-f)*y).sum())<1e-10
    p=np.minimum(1.,(gamma*y/v)**2)
    a=np.where(p>0,np.maximum(v/gamma,abs(y)),0.)
    assert np.max(abs(a*np.sqrt(p)-abs(y)))<1e-10
    assert np.max(a*p-gamma*y**2/v)<1e-10
    own=max(np.max(a.sum(1)/r[:,None]),np.max(a.sum(0)/c[:,None]))
    assert own<=1/gamma+gamma/4+1e-8
    avg=(a*p).sum(2)
    assert max(np.max(avg.sum(1)/r),np.max(avg.sum(0)/c))<=gamma+1e-8
    bins=[np.unique(np.r_[0.,p[:,:,j].ravel(),1.]) for j in range(k)]
    units=[np.arange(len(z)-1) for z in bins]
    ins=np.asarray(list(itertools.product(*units)))
    u,vv=[np.column_stack([b[ins[:,j]+d] for j,b in enumerate(bins)]) for d in range(2)]
    proposed=a[None,:,:,:]*(p[None,:,:,:]>=(u+vv)[:,None,None,:]/2)
    row=proposed.sum((2,3))/r
    col=proposed.sum((1,3))/c
    denom=np.maximum(1,np.maximum(row[:,:,None],col[:,None,:]))
    accepted=proposed/denom[:,:,:,None]
    total=accepted.sum(-1)
    assert np.max(total.sum(1)-c)<1e-10 and np.max(total.sum(2)-r)<1e-10
    width=vv-u
    # Integrate U_j^{-1/2} exactly while the accepted amounts are constant.
    expectation=np.einsum('r,rj,rilj->ilj',np.prod(width,axis=1),2/(np.sqrt(u)+np.sqrt(vv)),accepted)
    assert np.min(expectation-2*abs(y)/3)>-1e-10
    lhs=np.sum(expectation*x*abs(g))
    rhs=(x*f*y).sum()*2/3
    assert lhs>=rhs-1e-10
    return dict(rectangles=len(ins),ratio=lhs/max(rhs,1e-9),worst_backing=np.min(expectation/np.maximum(abs(y),1e-20)))


def check_one(r,c,v,y,z,f):
    a,b,k=f.shape
    x=z/np.linalg.norm(z)
    g=centered(f,r,c)
    reward=np.linalg.norm(g*x,axis=-1)
    W,p=coupling(r,c)(reward)
    T=(x*g)*p[:,:,None]/reward[:,:,None]
    Y=transpose_centered(T,r,c)
    assert abs((Y*x*f).sum()-W)<1e-8
    valid(Y/4,r,c)
    t=menu.Kind(menu.pair_channel(np.ones((a,b),bool),.35),f.reshape(-1,k))
    m=np.r_[.35*r,.65*c]
    C=lg.dual([t],[1],[m],common=True,x=x)[0]
    assert W<=4*C+5e-6
    return dict(W=W,K=C,ratio_center=W/C)


def block(amplitudes,w):
    k=len(amplitudes[0])
    size=len(w)*2*k
    a=np.zeros((size,size,k))
    for i,amp in enumerate(amplitudes):
        ix=slice(i*2*k,(i+1)*2*k)
        a[ix,ix]=menu.shifts(amp).f.reshape(2*k,2*k,k)
    t=menu.Kind(menu.pair_channel(np.ones((size,size),bool)),a.reshape(-1,k))
    m=np.tile(np.repeat(w/(2*k),2*k),2)/2
    return t,m


def blocks():
    for k in (2,3,4):
        for d in [np.sqrt(2.)-1,.31,.74]:
            amplitudes=np.full((k,k),d)
            np.fill_diagonal(amplitudes,1.)
            w=np.full(k,1/k)
            t,m=block(amplitudes,w)
            bval,_,_=lg.dual([t],[1],[m])
            dval=np.linalg.norm(amplitudes[0])/np.sqrt(k)
            assert abs(bval-dval)<6e-6
            for x in [np.ones(k),np.arange(k)+1.,np.eye(k)[0]]:
                x=x/np.linalg.norm(x)
                cval,_,_=lg.dual([t],[1],[m],common=True,x=x)
                exact=w@np.max(x[None,:]*amplitudes,axis=1)
                assert abs(cval-exact)<5e-6
                yield dict(k=k,d=d,x=str(x),Q_numeric=bval,D=dval,C_dir=cval,K_exact=exact)


def main():
    rng=np.random.default_rng(184576)
    rows=[]
    for h,w,k in [(2,2,2),(3,3,3),(4,2,3),(5,6,2),(2,2,4)]:
        for i in range(6):
            d=sample(rng,h,w,k)
            row=dict(h=h,w=w,k=k,rep=i,**verify_moment(*d),**check_one(*d))
            rows.append(row)
    write('complete_check.csv',rows)
    print('independent centering, energy, acceptances and conditional moments',len(rows),'min weighted margin',min(v['worst_backing'] for v in rows))
    b=list(blocks())
    write('complete_blocks.csv',b)
    print('block checks',len(b),max(abs(v['Q_numeric']-v['D']) for v in b))


if __name__=='__main__':main()
