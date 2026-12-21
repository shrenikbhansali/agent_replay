"""Independent exhaustive checks of the zero-error-visit result."""
from visit_codes import *
from itertools import permutations,product
from pathlib import Path
import csv

@lru_cache(None)
def all_programs(strings):
    """All sorted loss vectors. Each continuation has a common shift, so order never matters."""
    if strings==('',):return {(0,)}
    symbols=sorted(set(x[0]for x in strings))
    groups=[tuple(x[1:]for x in strings if x[0]==v) for v in symbols]
    assert tuple(x[0]for x in strings)==tuple(sorted(x[0]for x in strings))
    outcomes=set()
    for chosen in range(-1,len(groups)):
        for base in product(*map(all_programs,groups)):
            outcomes.add(tuple(sorted(w+int(j!=chosen)for j,b in enumerate(base)for w in b)))
    return outcomes

def direct(strings,requests,x):
    """Brute-force Boolean draft programs using raw request partitions and no 'end' oracle."""
    @lru_cache(None)
    def go(active,i,t,wrong):
        if not active:return 0
        if i==len(strings[0]):
            assert len(active)==1
            return 1
        if t==len(requests):
            assert len({s[i]for s in active})==1
            return (x if wrong else 1)*go(active,i+1,0,False)
        menu=requests[t]
        def evaluate(draft):
            yes=tuple(s for s in active if menu[s[i]]==draft)
            no=tuple(s for s in active if menu[s[i]]!=draft)
            return go(yes,i,t+1,wrong)+go(no,i,t+1,True)
        return max(map(evaluate,set(menu.values())))
    return go(strings,0,0,False)

def check():
    for text in ('A','AA','AB','AAA','AAB','AABB','ABC','AABC'):
        strings=tuple(sorted(set(''.join(s)for s in permutations(text))))
        c=histogram(text)
        assert len(strings)==space(c)
        vectors=all_programs(strings)
        lengths=range(len(text)+1)
        for k in lengths:
            assert max(sum(y<=k for y in v)for v in vectors)==tail(c,k)
        assert min(sum(v)for v in vectors)==risk(c)
        # All binary questions determine the label from the receipt to either draft.
        req=[dict(A=0,B=0,C=1),dict(A=0,B=1,C=1)]
        if set(text)<=set('ABC'):
            for x in [Fraction(0),Fraction(1,3),Fraction(1,2),Fraction(1)]:
                assert direct(strings,req,x)==mass(c,x)
        values={k:sum(x**k/mass(c,x)for x in MIX)/len(MIX)for k in lengths}
        assert all(sum(values[y]for y in v)<=1 for v in vectors)
        for x in MIX:
            assert max(sum(x**y for y in v)for v in vectors)==mass(c,x)
        print('exact',text,len(strings),len(vectors),flush=True)
    for n in range(1,21):
        c=(1,)*n
        poly=[1]
        for i in range(n):
            poly=[a+b*i for a,b in zip(poly+[0],[0]+poly)]
        assert sum(poly)==space(c)and sum(k*p for k,p in enumerate(poly))==risk(c)
        for j in range(n+1):assert tail(c,j)==sum(poly[:j+1])
        for x in MIX:
            assert sum(p*x**k for k,p in enumerate(poly))==mass(c,x)
            assert mass(c,x)==prod(1+x*j for j in range(n))
    c=histogram(list(range(19))+[0])
    assert space(c)==factorial(20)//2
    print('verified distinct n=1..20')
    path=Path(__file__).resolve().parents[1]/'results/cl/visits/codes'
    path.mkdir(parents=True,exist_ok=True)
    with open(path/'cdf.csv','w')as f:
        w=csv.writer(f)
        w.writerow(['affected','max_histories','total','probability','surprise','savings','expected_converse','multiplier'])
        for j in range(21):
            a=tail(c,j)
            w.writerow([j,a,space(c),a/space(c),log2(space(c)/a),savings(c,j),*converse(c,j)])
    print('population',space(c),'bits',log2(space(c)),'optimal mean',risk(c)/space(c))
if __name__=='__main__':check()

