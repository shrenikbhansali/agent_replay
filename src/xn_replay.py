"""Independent literal permutation replays for study 107, run only after validation.

The count laws use no replay seeds. Here rows are permuted, actual binary
grades are looked up, and the same verification sample answers every
query. Cross-checks with the paid generators include the complete index sets.
Running this script consumes no grade budget. See notes 107 and 109.
"""
import csv,sys,math,time
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
import xn, xn_stage as stage, xn_method as xm
import four_round as prev
import stats_io as io
import point_law as theory

N=50_000
REPS=4096
METHODS=xn.ARMS+('mixed_base','previous','uniform')
OUT=io.RES/'xnli'
GROUP=lru_cache(maxsize=None)(xm.grouped_count)

def certified():
    state=xn.load(xn.FINISHED)
    assert state['changed']==0 and state['commit']==xn.digest(xn.COMMIT)
    assert state['files']==stage.files(state['files'])
    return xn.restore(xn.BASE/'views.npz',state['views'])


def total(n,h,c,C,L,p,H,h0):
    a=C-c;s=L-h;r=n-p
    q=H+F((C-H)*r,r-h)
    return q-(c-H)*F(s-a,s)*(F(r,r-h)-F(r,r-h0))


def simulate(part,perm,rng,Y):
    """An independent translation of the schedules on a shuffled Y vector."""
    if part==2:
        seen=hits=waves=0
        while seen+2*hits<N:
            k=max(1,(N-seen-2*hits)//3)
            waves+=1
            plus=int(Y[seen:seen+k].sum())
            if seen+k+2*(hits+plus)>N:
                assert plus==k==1
                screened=seen+1
                break
            seen+=k;hits+=plus
        else:screened=seen
        idx=perm[:seen][Y[:seen]]
        return idx,F(N*hits,seen),0,screened+2*hits,waves+int(hits>0)
    if part==3:
        K=N//6+1
        for b in range(1,4):
            C=int(Y[:b*K].sum())
            if b*K+2*C>N-3*K:break
        q=GROUP(N,K,N-3*K,b,C)
        return perm[:b*K][Y[:b*K]],q,0,b*K+2*C,b+int(C>0)
    if part==6:
        seen=N//3
        idx=perm[:seen][Y[:seen]]
        return idx,F(N*len(idx),seen),0,3*seen,1
    if part==5:
        p=3125;H=int(Y[:p].sum())
        L=prev.length(H)
        choose=lambda x:prev.reserve(L,x)
    elif part==1:
        for p in (256,1024,4096,16384):
            H=int(Y[:p].sum())
            if H>=64 or p==16384:break
        v=H+7+math.isqrt(4*H)
        L=min(33600,3*(N-p)//4,min(i*(1<<k) for k in range(14) for i in range(8,16)
                                      if i*(1<<k)*(p+2*v)>=2*N*v))
        choose=lambda x:2*min((L-1)//2,1+53*N*x//(52*(N-L)+106*x))
    else:
        assert part==0
        p=H=0;L=11250
        initial=4-int(rng.integers(20)==0)
        choose=lambda x:2*xm.three_round.quota(x,initial)
    c=int(Y[:N-L].sum())
    h=choose(c)
    seen=N-h
    population=perm[:seen][Y[:seen]]
    C=len(population);j=min(C,h//2)
    idx=rng.choice(population,j,replace=False) if j and (part==0 or C!=j) else population
    assert len(idx)==j
    q=total(N,h,c,C,L,p,H,choose(c-1) if c>H else h)
    g=d=0
    if part==0 and c<=900 and h>2*C:
        g=h-2*C
        z=int(Y[seen:seen+g].sum())
        f=lambda r:F(min(10+r,20)*(h-2*r),20) if 0<=r<h//2-1 else F(0)
        b=F(C-c,L-h)
        d=F(z,g)*((1-b)*f(C)+b*f(C-1))-b*f(C-1)
    return idx,q,d,seen+2*j+g,3-int(not part)+int(bool(j+g))


def compare(sid,bits):
    perm=xn.order(sid)
    for part in range(4):
        state=xm.masks(sid,part,lambda r:(bits[0,r.current],bits[1:,r.previous]))
        idx,q,d,cost,waves=simulate(part,perm,np.random.default_rng([xn.SEED,2,sid,part]),bits[0,perm])
        assert state['order']==xn.order_hash(idx)
        assert q==F(*state['q']) and d==F(*state['offset'])
        assert cost==state['cost'] and waves==state['waves']
    print('physical order and estimates replicated',sid)


def codes(meta,bits):
    lang,genre=meta['lang'].astype(int),meta['genre'].astype(int)
    return 4*(10*lang+genre)+2*(~bits[1])+(~bits[2])


def tallies(code,idx):
    bins=np.bincount(code[idx],minlength=400)
    counts=bins.reshape(10,10,4).sum(1)
    pair=counts[:,[2,1]]+counts[:,3:]
    t=pair.sum(0)
    return np.concatenate((t,pair.ravel(),bins,[t[0]-t[1],len(idx)]))


def real_marks(bits):
    t1=(bits[0]&~bits[1])
    t2=(bits[0]&~bits[2])
    return int((t1!=t2).sum())


def play(sid,bits,meta,reps):
    compare(sid,bits)
    code=codes(meta,bits)
    truth=tallies(code,np.flatnonzero(bits[0]))
    t0=time.monotonic()
    err=np.empty((7,reps,424))
    use=np.empty((7,reps,3))
    for r in range(reps):
        perm=np.random.default_rng([xn.SEED,4,sid,r]).permutation(N)
        Y=bits[0,perm]
        for i in (0,1,2,3,5,6):
            rng=np.random.default_rng([xn.SEED,5,sid,r,i])
            idx,q,d,cost,waves=simulate(i,perm,rng,Y)
            assert cost<=N and 1<=waves<=N and (len(idx)>0 or q==0)
            assert bits[0,idx].all()
            err[i,r]=tallies(code,idx)*float(q/max(len(idx),1))-truth
            use[i,r]=[cost,waves,len(idx)]
            if i==0:
                err[4,r]=err[i,r]
                use[4,r]=use[i,r]
                err[0,r,:2]+=float(d)
        if (r+1)%512==0:print(sid,r+1,'through',round(time.monotonic()-t0,1),GROUP.cache_info())
    return truth,err,use



def cross(sid,bits,meta):
    truth,err,use=play(sid,bits,meta,REPS)
    answers=stage.read('answers')
    tab=[p for p in answers if int(p['sid'])==sid and p['method']=='stopped']
    assert [p['query'] for p in tab]==stage.names_of_counts()+['t1-t2','m']
    assert [int(p['truth']) for p in tab]==truth.tolist()
    m=int(truth[-1]);sq=real_marks(bits)
    law={x['method']:x for x in theory.all_rules(m)}
    # For secondary queries the mixed estimator is its base alone.
    results=[];summary=[];pooled=[]
    for i,name in enumerate(METHODS):
        avg=use[i].mean(axis=0)
        se=use[i].std(axis=0,ddof=1)/math.sqrt(REPS)
        expected=law[name]
        row=dict(**xn.identifier(sid),method=name,n=REPS)
        for l,key in enumerate(('cost','waves','verified')):
            row[key]=float(avg[l]);row[key+'_se']=float(se[l])
            row[key+'_law']=expected[key]
            row[key+'_min']=int(np.min(use[i,:,l]))
            row[key+'_max']=int(np.max(use[i,:,l]))
        summary.append(row)
        e=err[i]
        mart=e.mean(axis=0);bse=e.std(axis=0,ddof=1)/math.sqrt(REPS)
        mse=(e*e).mean(axis=0);vse=(e*e).std(axis=0,ddof=1)/math.sqrt(REPS)
        v=[]
        for j,(a,t) in enumerate(zip(tab,truth)):
            rec=expected if i or j<2 else law['mixed_base']
            v.append(theory.raw(rec,int(t),sq if j==422 else int(t)))
            if v[-1]<1.e-10:assert np.max(abs(e[:,j]))<1.e-6
            result=dict(**xn.identifier(sid),method=name,query=a['query'],truth=int(t),
                        bias=mart[j],bias_se=bse[j],empirical=mse[j],se=vse[j],law=v[-1],
                        z=(mse[j]-v[-1])/vse[j] if vse[j]>1.e-15 else '',
                        pp=math.sqrt(v[-1])/500)
            results.append(result)
        for label,sel in [('primary',slice(0,2)),('language',slice(2,22)),('bins',slice(22,422)),
                          ('contrast',slice(422,423)),('current',slice(423,424))]:
            w=(e[:,sel]**2).mean(axis=1)
            val=np.mean(v[sel])
            stderr=w.std(ddof=1)/math.sqrt(REPS)
            z=(w.mean()-val)/stderr if stderr>1.e-12 else ''
            pooled.append(dict(**xn.identifier(sid),method=name,test=label,law=val,replay=w.mean(),se=stderr,z=z))
            if label=='primary':print(name,'pooled squared loss',round(val,5),round(w.mean(),5),
                                      'se',round(stderr,4),'std units',z)
    for label,data in [('replay',results),('pooled',pooled),('resources',summary)]:
        io.write(f'xnli/{label}_{sid}.csv',data)


def synthetic():
    # No model grades. Exercise all the planners and duplicate the scores.
    for i,m in enumerate((1,20,475,8120,31521,50000)):
        perm=np.random.default_rng([109117,i]).permutation(N)
        x=np.zeros((3,N),bool)
        x[0,perm[:m]]=True
        x[1]=np.arange(N)%3==0;x[2]=np.arange(N)%5==0
        meta=dict(lang=np.arange(N)%10,genre=np.arange(N)//10%10)
        idx=np.flatnonzero(x[0])
        np.testing.assert_array_equal(tallies(codes(meta,x),idx)[:422],
                                      stage.counts(meta,idx,~x[1:,idx]))
        truth,y,u=play(i,x,meta,6)
        assert y.shape==(7,6,424) and u[:,:,0].max()<=N
        assert ((y[:,:,0]-y[:,:,1])-y[:,:,-2]).max()<=1.e-8
        print('synthetic ok',i,m)


if __name__=='__main__':
    if sys.argv[1]=='test':synthetic()
    else:
        sid=int(sys.argv[1])
        cross(sid,certified()[f'bit{sid}'],xn.inputs(sid%2))

