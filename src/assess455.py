"""Assess automatically revised orders, using only decisions and dispositions."""
from adapt452 import *
from rank433 import slope,penalty
from observed453 import levels,small,best
from reject422 import binom_tail
W=8
@lru_cache(8192)
def walking(n,L):
    p=maximum(int(n),int(L))
    return cutoff(p,FIVE),cutoff(p,HALF)
@lru_cache(2048)
def pilotcharge(n):
    n=int(n);lo=0;hi=n
    while lo<hi:
        mid=(lo+hi)//2
        if binom_tail(n,mid+1)<=HALF:hi=mid
        else:lo=mid+1
    assert binom_tail(n,lo+1)<=HALF<binom_tail(n,lo)
    return 2*lo-n
def disclosures(F,r,approved,ledger,create_reader):
    assert np.sum(approved>=0)+np.sum(ledger>=0)==F.n
    orders={}
    for mode in ('fixed','adaptive'):
        orders[mode]=record(F,approved,create_reader(ledger),mode,r)
    assert orders['fixed']['chunks'][0]==orders['adaptive']['chunks'][0]
    return orders
def series(a):
    v=np.array(a['v'],int)
    Z=(v==0).astype(int)-(v==1).astype(int)
    return np.r_[0,Z.cumsum()],np.r_[0,abs(Z).cumsum()]
def tariff(table,n,m,F,key):
    if key=='count':
        b,c,h=map(int,table[n])
        return (F+b-1)//W,(F+c-1)//W,(F+h-1)//W,W
    l=dict(flat=0,linear=slope(m),length=24)[key]
    b,c=walking(n,l)
    cost=np.array(penalty(n,l))
    return cost+b-1,cost+c-1,None,l
def register(tariffs,m,orders):
    out={}
    for mode,rec in orders.items():
        ids=rec['ids']
        n=len(ids);s,f=series(rec)
        moves=len(rec['dt'])
        assert n>0
        def setting(perm,dev,can=False,net=False,proposal=0,intercept=None,admitted=None,family=None):
            q=np.asarray(perm,bool)
            assert len(q)==n
            val=int(np.diff(s)[q].sum())
            return dict(use=np.flatnonzero(q).tolist(),dev=int(dev),score=val,F=int(np.diff(f)[q].sum()),
                    proposal=proposal,limit=intercept,netlimit=net if can else None,pass5=admitted,
                    family=family)
        def prefix(t):
            return np.arange(n)<t
        def amount(j):return int(math.floor(moves*j/n+.5))
        z={}
        for key in ('flat','count','linear','length'):
            if mode=='fixed'and key not in ('flat','count'):continue
            correction,other,family,ell=tariff(tariffs,n,m,f,key)
            i=int((s-correction)[1:].argmax())+1
            limit=int(s[i]-correction[i])
            extra=None if family is None else int((s-family)[1:].max()>0)
            for test in ('gate','open'):
                allow=limit>0 or test=='open'
                j=i if allow else 0
                net=int(s[j]-other[j])if j else 0
                z[key+'_'+test]=setting(prefix(j),amount(j),True,net,i,limit,int(limit>0),extra)
            if key=='count':
                assert best(np.diff(s),W,int(tariffs[n,0]))['k']==i
        if mode=='fixed':
            cond=np.array(rec['sign'],bool)
            d=int(cond.sum());a=int(np.diff(s)[cond].sum());b=int(np.diff(f)[cond].sum())
            for src in ('normal','small'):
                charge=threshold(d)-1 if src=='normal'else small(d,b)[1]
                yes=a>charge
                z['positive_'+src]=setting(cond if yes else prefix(0),rec['plus']if yes else 0,
                                            proposal=d,intercept=a-charge,admitted=int(yes))
        else:
            z['refit']=setting(rec['refit'],rec['plus'])
            z['teacher']=setting(prefix(0),0)
            z['student']=setting(prefix(n),moves)
        z['positive']=setting(rec['sign'],rec['plus'])
        out[mode]=z
    return out
def commitments(F,r,A,B,create_reader,tariffs):
    orders=disclosures(F,r,A,B,create_reader)
    m=int(sum(orders['fixed']['sign']))
    agents=register(tariffs,m,orders)
    return dict(orders=orders,favorable=m,policies=agents)
def calc(F,Y,j,x,mode,rule,vals,r,old=None):
    # All outcomes are available here only after assignments and proposals have been registered.
    n=F.n
    O=Y[:n,0];D=Y[:n,1]-O
    pending=j==2;attempted=~pending
    a=np.where(attempted,Y[np.arange(n),np.minimum(j,1)],0)
    assert np.isin(a,[0,1]).all()
    adjusted=int(((2*a-1)*((j==1).astype(int)-(j==0).astype(int))).sum())
    pilot=int(D[j==1].sum())
    nA=int(sum(attempted));low=(adjusted-pilotcharge(nA))//2
    assert adjusted-2*pilot==int(np.sum((2*O-1)*((j==1).astype(int)-(j==0).astype(int))))
    A=x['orders'][mode]
    ix=np.array(A['ids'],int)
    assert set(ix)==set(np.where(a==0)[0])and j[ix].tolist()==A['v']
    q=x['policies'][mode][rule]
    take=ix[np.array(q['use'],int)]
    actual=D[take]*pending[take];solved=int(actual.sum())
    s,f=series(A);p=np.r_[0,np.cumsum(D[ix]*pending[ix])]
    allgood='';wrong='';netlb='';netok='';fail=''
    if rule.endswith(('_gate','_open')):
        cost,net,z,ell=tariff(vals,len(ix),x['favorable'],f,rule.split('_')[0])
        assert int((s-cost)[1:].argmax()+1)==q['proposal']
        i=q['proposal']
        assert q['limit']==s[i]-cost[i]
        allgood=int(((s-cost)[1:]<=p[1:]).all())
        wrong=int(q['pass5']and p[i]<=0)
        if z is not None:assert q['family']==int((s-z)[1:].max()>0)
        netlb=low+q['netlimit'];netok=int(netlb<=pilot+solved)
        assert solved==int(p[len(take)])
    if rule.startswith('positive_'):
        keep=np.array(A['sign'],bool)
        g=int((D[ix]*pending[ix])[keep].sum())
        allgood=int(q['limit']<=g);wrong=int(q['pass5']and g<=0)
    use=np.zeros(n,int);use[take]=1
    total=int(Y[np.arange(n),np.where(attempted,j,use)].sum())
    assert total==int(O.sum())+pilot+solved
    ixdev=A['dt'][:q['dev']]
    ch=np.zeros(len(F.dev),int);ch[ixdev]=1
    transfer=Y[n:][np.arange(len(F.dev)),ch]
    doc=dict(draw=r,trial=mode+'_'+rule,n=n,attempted=nA,success=int(sum(a)),pending=int(sum(pending)),pilot=pilot,
          pilot_est=adjusted/2,attempt_lb=low,changed=int(sum(pending[take])),wins=int(sum(actual>0)),losses=int(sum(actual<0)),
          pending_gain=solved,gain=pilot+solved,helped=int(pilot+solved>0),service=total,vote=q['score'],bias=q['score']-solved,
          voted=q['F'],maximum=int(p.max()),approve=q['pass5']if q['pass5']is not None else '',wrong=wrong,
          family=q['family']if q['family']is not None else '',covers=allgood,netlb=netlb,netok=netok,
          positive_net=int(netlb>0)if netlb!=''else '')
    return doc,transfer
