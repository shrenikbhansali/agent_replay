"""Exact integer risks with independent changes to categorical user preferences."""
from cl_visit import *
from fractions import Fraction
from itertools import combinations
import csv,time
RATES=(0,1,4,10) # units of 1/20
KEEPS=(0,10,15,20)
DIR=PANEL/'revisions'
def channel(dims,unit):
    """Unnormalized integers. Original values index rows, today's values index columns."""
    mats=[np.full((d,d),unit,dtype=np.int64)for d in dims]
    for d,x in zip(dims,mats):np.fill_diagonal(x,(20-unit)*(d-1))
    p=mats[0]
    for x in mats[1:]:p=np.kron(p,x)
    denom=math.prod(20*(d-1)for d in dims)
    assert (p.sum(0)==denom).all()and (p.sum(1)==denom).all()
    return p,denom
def dynamic(weights,seq,check=False):
    """Return exact summed cost for each initial proposal, with optimal continuation.
    A genie reveals the old value immediately after this proposal.
    """
    n=len(weights);assert seq
    weights=list(map(int,weights));total=sum(weights)
    w=[0]*(1<<n)
    for s in range(1,1<<n):
        b=s&-s;w[s]=w[s^b]+weights[b.bit_length()-1]
    root=sum(1<<i for i,v in enumerate(weights)if v)
    @lru_cache(None)
    def solve(t,z):
        if t==len(seq)or not z&(z-1):return 0
        return min(w[z^k]+solve(t+1,k)+solve(t+1,z^k)for a in seq[t]if(k:=z&a))
    def value(first):
        k=root&first
        return total-w[k]+solve(1,k)+solve(1,root^k)
    outputs=[value(a)for a in seq[0]]
    if check:assert pop_dp(weights,seq,trace=True)==min(outputs)
    assert solve(0,root)==min(outputs)
    solve.cache_clear()
    return outputs
@lru_cache(None)
def first_all(dims,unit,seq):
    p,d=channel(dims,unit)
    if unit==0:
        out=np.array([[0 if a&(1<<i)else d for a in seq[0]]for i in range(len(p))])
    else:
        # Simultaneous renaming of each field preserves equality partitions and transition weights.
        grid=list(product(*(range(u)for u in dims)))
        root=dynamic(p[0],seq)
        out=[]
        for old in grid:
            perm=[grid.index(tuple((v-u)%m for u,v,m in zip(old,y,dims)))for y in grid]
            def renumber(mask):
                return sum(1<<j for i,j in enumerate(perm)if mask&(1<<i))
            for part in set(seq):assert set(map(renumber,part))==set(part)
            out.append([root[seq[0].index(renumber(a))]for a in seq[0]])
        out=np.array(out,dtype=np.int64)
    assert (out.min(1)==out.min()).all()
    return out,d
@lru_cache(None)
def histograms(counts):
    n=sum(counts)
    panels=np.array(list(product(*(range(c+1)for c in counts)))[1:],np.int64)
    weight=np.array([math.prod(math.comb(c,int(k))for c,k in zip(counts,row))for row in panels],np.int64)
    sizes=panels.sum(1)
    for m in range(1,n+1):
        assert weight[sizes==m].sum()==math.comb(n,m)
    return panels,weight,sizes

@lru_cache(None)
def aggregate(counts,shape,cost,d):
    """Average over how many copies remain at a visit and their hidden identities."""
    n=sum(counts);z=np.array(cost,dtype=np.int64).reshape(shape)
    panels,weight,sizes=histograms(counts)
    # Exact weighted sums, bounded by 20*2^20*1600*16.
    best=(panels@z).min(1)
    bysize=[Fraction(int(weight[sizes==m]@best[sizes==m]),n*m*math.comb(n,m)*d)for m in range(1,n+1)]
    return sum(bysize)
def anon(counts,mat,d=1):
    return aggregate(tuple(map(int,counts)),mat.shape,tuple(map(int,mat.ravel())),int(d))
def linked(counts,mat,d=1):
    return Fraction(int(counts@mat.min(1)),int(sum(counts))*d)
def exact(pub,order,unit,audit=False):
    first=next(pub['key'][j]for j in order if len(pub['local'][j])>1)
    informed=Fraction(0);gap=Fraction(0)
    for i,k in enumerate(BASE):
        seq=tuple(pub['local'][j]for j in order if pub['key'][j]==i and len(pub['local'][j])>1)
        dims=tuple(map(len,pub['schema'][k]['options']))
        counts=np.bincount(pub['index'][:,i],minlength=math.prod(dims))
        costs,d=first_all(dims,unit,seq)
        if audit:
            p,_=channel(dims,unit)
            for j,x in enumerate(p):assert np.array_equal(costs[j],dynamic(x,seq,True))
        cost=linked(counts,costs,d)
        if i==first:gap=anon(counts,costs,d)-cost
        informed+=cost
    assert gap>=0 and (unit>0 or informed==0)
    return informed,gap,BASE[first]

def check():
    for n in range(2,8):
        for dim in (2,3,4):
            cards=np.array([1+i%dim for i in range(n)])-1
            counts=np.bincount(cards,minlength=dim)
            for z in range(3):
                rng=roll('217 prior check',n,dim,z)
                cost=np.array([[rng.randrange(11)for _ in range(4)]for i in range(dim)])
                ref=sum(Fraction(sum(int(cost[cards[list(ix)]].sum(0).min())for ix in combinations(range(n),m)),
                                 m*n*math.comb(n,m))for m in range(1,n+1))
                assert anon(counts,cost)==ref>=linked(counts,cost)
    # Symmetric binary channel at change rate .5. Even an old record gives no advantage.
    for steps in (1,3,7):
        mat,d=first_all((2,),10,((1,2),)*steps)
        assert anon([3,1],mat,d)==linked(np.array([3,1]),mat,d)==Fraction(1,2)
    print('verified grouped subsets, exact integer Bellman checks and binary endpoints',flush=True)
def main():
    check()
    tab={(int(r['seed']),int(r['layout'])):r for r in csv.DictReader(open(PANEL/'prior/prior.csv'))}
    logs=[];start=time.monotonic()
    for s in SEEDS:
        pub=public(s)
        for j,order,seq in schedules(s):
            for unit in RATES:
                link,gap,t=exact(pub,order,unit,j==0 and s==SEEDS[0])
                prev=tab[s,j]
                hard=Fraction(int(prev['exact_num']),int(prev['exact_den']))if unit==0 else None
                if hard is not None:assert hard>=link+gap
                logs.append(dict(seed=s,layout=j,unit=unit,rate=unit/20,first=t,linked=float(link),
                       penalty=float(gap),genie=float(link+gap),bound=float(hard if hard is not None else link+gap),
                       linked_num=link.numerator,linked_den=link.denominator,gap_num=gap.numerator,gap_den=gap.denominator))
        print('computed',s,round(time.monotonic()-start,2),flush=True)
    keys=['linked','penalty','genie','bound']
    per=list(grouped(logs,['rate','seed'],keys))
    means=list(grouped(per,['rate'],keys,True))
    for k,v in [('prior',logs),('prior_seed',per),('prior_mean',means)]:save(DIR/(k+'.csv'),v)
    for r in means:print(r['rate'],*(round(r[k],6)for k in keys))
    print('verified',len(logs),'schedule/rate pairs',first_all.cache_info(),aggregate.cache_info(),flush=True)
if __name__=='__main__':main()
