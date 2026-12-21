"""Rebuild the masked histories, verify every adaptive decision and only then join pending results."""
from bridge452 import *
from grade437 import pwrite
from execute437 import index
from reject422 import binom_tail
from collections import defaultdict
CHECK=BASE/'assessment.json'
def pilot_charge(d,alpha=HALF):
    lo=0;hi=d
    while lo<hi:
        mid=(lo+hi)//2
        if binom_tail(d,mid+1)<=alpha:hi=mid
        else:lo=mid+1
    assert binom_tail(d,lo+1)<=alpha<binom_tail(d,lo)
    return 2*lo-d
def verify():
    stamp=read(HASH)
    assert stamp==dict(inputs=files(),source=private(),coins=sha(KEY),attempts=sha(LOG),choices=sha(ROLL))
    a=read(LOG);b=read(ROLL)
    assert b['attempts']==sha(LOG)
    F=features()
    assert b['data']==solve(F,a['released'],a['reserved'])
    J=data(F);Y,C=Yparts(F)
    for r,j in enumerate(J):
        w,m=history(Y,j)
        assert np.array_equal(w,a['released'][r])and np.array_equal(m,a['reserved'][r])
    return F,J,Y,C,b['data']
def stats(F,Y,C,j,d,r):
    n=F.n;hold=j==2;tried=~hold
    vals=Y[:n];dev=Y[n:];z=np.arange(n);u=np.arange(len(dev))
    gap=vals[:,1]-vals[:,0]
    N=int(sum(tried))
    reward=np.where(tried,vals[z,np.minimum(j,1)],0)
    pilot=int(gap[j==1].sum())
    pilot_hat=int(((2*reward-1)*((j==1).astype(int)-(j==0).astype(int))).sum())
    pilot_l=(pilot_hat-pilot_charge(N))//2
    assert int(reward.sum())==int(vals[tried,0].sum())+pilot
    assert pilot_hat-2*pilot==int(np.sum((2*vals[:,0]-1)*((j==1).astype(int)-(j==0).astype(int))))
    wrong=tried&(reward==0)
    sign=wrong*((j==0).astype(int)-(j==1).astype(int))
    common=dict(draw=r,attempt=N,approved=int(reward.sum()),waiting=int(sum(hold)),pilot_gain=pilot,
               pilot_est=pilot_hat/2,pilot_l=pilot_l,pilot_cover=int(pilot>=pilot_l))
    rows=[];devout={}
    for key,o in d.items():
        ids=o['trace']['ids']
        assert set(ids)==set(np.where(reward==0)[0])and j[ids].tolist()==o['trace']['v']
        oracle=int(np.r_[0,(gap[ids]*hold[ids]).cumsum()].max())
        for rule,a in o['policies'].items():
            y=np.zeros(n,int);y[a['use']]=1
            assert not (y*reward).any()
            v=np.zeros(len(dev),int);v[a['dev']]=1
            name=key+'_'+rule
            if name=='shuffle_refit':continue
            real=gap*y*hold
            A=np.where(tried,j,y)
            total=int(vals[z,A].sum());gain=int(real.sum())
            assert total-int(vals[:,0].sum())==gain+pilot
            vote=int(sign@y)
            assert vote==a['score']
            check=rule in ('flat','family','best')
            if check:
                k=a['proposal']
                S=np.r_[0,np.cumsum(sign[ids])]
                assert int(S.argmax())==k and int(S[k])==a['raw']
                assert a['use'] in (ids[:k],[])
                assert gain<=oracle
                if a['use']:assert vote==int(S[k])
            devout[name]=dev[u,v]
            rows.append(dict(**common,method=name,raw=vote,switch=int(hold@y),fixed=int((real>0).sum()),
                 lost=int((real<0).sum()),gain=gain,bias=vote-gain,net=total-int(vals[:,0].sum()),service=total,
                 commands=int(C[z,A].sum()),dev=int(devout[name].sum()),delta_dev=int(devout[name].sum()-dev[:,0].sum()),
                 oracle=oracle if check else '',cut=a.get('proposal',''),pass5=a.get('flat',''),family=a.get('family',''),
                 lower=a.get('lower',''),net_l=a['paid_lower']+pilot_l if check else '',
                 net_cover=int(total-int(vals[:,0].sum())>=a['paid_lower']+pilot_l)if check else '',
                 wrong=int(a['flat']and gain<=0)if rule=='flat'else ''))
    return rows,devout
def report(F,Y,rows,transfer):
    meta=index();room=[meta[u]['scene']for u in F.ids[F.n:]]
    groups=sorted(set(room));assert len(groups)==22
    rng=np.random.default_rng(452)
    counts=rng.multinomial(22,np.full(22,1/22),10000)
    A=(np.array(room)[None,:]==np.array(groups)[:,None]).astype(float)
    den=counts@A.sum(1)
    byname={k:np.mean(y,0)for k,y in transfer.items()}
    vals=sorted(transfer)
    base=Y[F.n:,0]
    assert np.array_equal(byname['adaptive_dense'],base)and np.array_equal(byname['adaptive_joint'],Y[F.n:,1])
    sums=[]
    for key in vals:
        R=[t for t in rows if t['method']==key]
        assert [t['draw']for t in R]==list(range(REPS))
        z={k:float(np.mean([v[k]for v in R]))if R[0][k]!=''else ''for k in R[0] if k not in ('draw','method')}
        z['method']=key
        for ref,alt in [('dense',base),('fixed',byname['fixed_best'])]:
            g=byname[key]-alt
            lo,hi=np.quantile((counts@(A@g))/den,[.025,.975])
            z[ref+'_diff']=float(g.mean());z[ref+'_lo']=float(lo);z[ref+'_hi']=float(hi)
        sums.append(z)
        print('outcome',key,*(round(z[k],3)if z[k]!=''else None for k in
            ('gain','bias','net','service','oracle','pass5','dense_diff')),flush=True)
    pairs=[]
    for a,b in [('adaptive_best','fixed_best'),('adaptive_flat','fixed_flat'),('adaptive_positive','fixed_positive'),
                ('adaptive_best','adaptive_refit'),('adaptive_best','adaptive_dense'),('adaptive_best','adaptive_joint'),
                ('shuffle_positive','adaptive_refit'),('adaptive_refit','adaptive_dense')]:
        W=lambda n:np.array([q['gain']for q in rows if q['method']==n])
        g=W(a)-W(b);assert len(g)==REPS
        pairs.append(dict(a=a,b=b,delta=float(g.mean()),std=float(g.std(ddof=1)),se=float(g.std(ddof=1)/np.sqrt(REPS)),
                better=int(sum(g>0)),tied=int(sum(g==0)),worse=int(sum(g<0)),low=int(g.min()),high=int(g.max())))
    return sums,pairs
def main():
    F,J,Y,C,data=verify();rows=[];transfer=defaultdict(list)
    for r,(j,d) in enumerate(zip(J,data,strict=True)):
        given,test=stats(F,Y,C,j,d,r);rows+=given
        for key,y in test.items():transfer[key].append(y)
    sums,pairs=report(F,Y,rows,transfer)
    sig={k:pwrite(BASE/(k+'.csv'),v)for k,v in zip(('trials','summary','pairs'),(rows,sums,pairs))}
    print('primary',pairs[0],flush=True)
    print('done',write(CHECK,dict(inputs=sha(HASH),grader=sha(ROOT/'src'/'judge452.py'),result=sig)),flush=True)
if __name__=='__main__':
    os.umask(0o077);main()
