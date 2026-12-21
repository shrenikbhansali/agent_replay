"""Reveal past values service by service. No post-feedback action discloses more than this."""
from cl_revise_prior import *
from itertools import permutations
def grouped_cost(tags,ids,costs,denom):
    table=defaultdict(list)
    for u,v in zip(tags,ids):table[u].append(int(v))
    return sum(Fraction(len(c),len(ids))*anon(np.bincount(c,minlength=len(costs)),costs,denom)for c in table.values())
def reference(tags,ids,costs,d):
    n=len(tags);total=Fraction(0)
    for p in permutations(range(n)):
        for i,x in enumerate(p):
            c=[ids[j]for j in p[i:]if tags[j]==tags[x]]
            a=costs[c].sum(0).argmin()
            total+=int(costs[ids[x],a])
    return total/(n*math.factorial(n)*d)
def check_class():
    for n in (3,5,6,7):
        for t in range(3):
            rng=roll('217 extra',n,t)
            ids=[rng.randrange(3)for i in range(n)]
            tags=[rng.randrange(t+1)for i in range(n)]
            q=np.array([[rng.randrange(8)for _ in range(3)]for _ in range(3)])
            assert reference(tags,ids,q,3)==grouped_cost(tags,ids,q,3)
    print('verified class decomposition by direct permutation',flush=True)
def lower(pub,order,unit):
    amounts=[];revealed=[]
    for j in order:
        k=pub['key'][j]
        if k in revealed or len(pub['local'][j])==1:continue
        dims=tuple(map(len,pub['schema'][BASE[k]]['options']))
        rules=tuple(pub['local'][q]for q in order if k==pub['key'][q]and len(pub['local'][q])>1)
        z,d=first_all(dims,unit,rules)
        tags=[tuple(row[revealed])for row in pub['index']]
        values=pub['index'][:,k]
        decided=grouped_cost(tags,values,z,d)
        known=linked(np.bincount(values,minlength=len(z)),z,d)
        assert decided>=known
        amounts.append(decided-known)
        revealed.append(k)
    assert len(revealed)==4
    return amounts
def run():
    check_class()
    rows={(int(x['seed']),int(x['layout']),int(x['unit'])):x for x in csv.DictReader(open(DIR/'prior.csv'))}
    out=[]
    for s in SEEDS:
        pub=public(s)
        for j,order,_ in schedules(s):
            for unit in RATES:
                x=rows[s,j,unit]
                link=Fraction(int(x['linked_num']),int(x['linked_den']))
                gap=Fraction(int(x['gap_num']),int(x['gap_den']))
                vals=lower(pub,order,unit)
                assert vals[0]==gap and min(vals)>=0
                agg=link+sum(vals)
                if unit==0:assert float(agg)<=float(x['bound'])+1e-9
                out.append(dict(seed=s,layout=j,unit=unit,rate=unit/20,linked=float(link),
                      full=float(link+gap),increment=float(sum(vals[1:])),service=float(agg),numerator=agg.numerator,
                      denominator=agg.denominator,**{'gap'+str(i+1):float(v)for i,v in enumerate(vals)}))
    assert len(out)==len(rows)
    keys='linked full increment service gap1 gap2 gap3 gap4'.split()
    seeds=list(grouped(out,['rate','seed'],keys))
    mean=list(grouped(seeds,['rate'],keys,True))
    for k,v in [('service',out),('service_seed',seeds),('service_mean',mean)]:save(DIR/(k+'.csv'),v)
    for v in mean:print(v['rate'],*(round(v[k],5)for k in keys))
    print('verified',len(rows),flush=True)
if __name__=='__main__':run()
