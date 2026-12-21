"""Strict answer scores. Unit of analysis is a final revision."""
from cl_world import *
from statistics import mean

def assess(rows,words,mode='canonical'):
    assert mode in ('canonical','alias')
    out=[]
    assert len(rows)==len(words) and len(rows)%5==0
    for i in range(0,len(rows),5):
        a=rows[i:i+5]
        assert [x['view']for x in a]==list(VIEWS)and len({x['id']for x in a})==1
        p=list(map(norm,words[i:i+5]))
        d,l,h,o,v=[y==norm(x['y'])if mode=='canonical'else y in x['alias']for x,y in zip(a,p)]
        out.append(dict(tag=a[0]['tag'],id=a[0]['id'],split=a[0]['split'],mode=mode,
                ordinary=d,listed=l,edited=h,irrelevant=o,review=v,F=l and h,R=l and o and v,
                all5=d and l and h and o and v,stale=p[2]in a[0]['archive'],noop=p[1]==p[2],
                review_override=p[4]in a[0]['changed'],other_change=p[3]!=p[0]))
    return out

def keys(results):
    return [k for k in results[0] if k not in ('tag','id','split','mode')]
def by_change(results):
    grouped=defaultdict(list)
    for x in results:grouped[(x['split'],x['mode'],x['tag'])].append(x)
    out=[]
    cols=keys(results)
    for (s,m,t),vals in sorted(grouped.items()):
        out.append(dict(split=s,mode=m,tag=t,n=len(vals),**{k:mean(v[k]for v in vals)for k in cols}))
    return out
def macro(results):
    cols=keys(results)
    units=by_change(results)
    assert len(set(x['mode']for x in units))==1
    assert len(units)==2*len(set(u['tag']for u in units))
    return {z:{k:mean(v[k]for v in units if v['split']==z)for k in cols}for z in EVALS}

def resolved(rows,words):
    # The oracle receives the standard answer from the same model on a blank live case.
    out=[]
    for i,x in enumerate(rows):
        if x['slot']>=0:y=x['memory'][x['slot']][1]
        else:y=words[i-i%5]
        out.append(y)
        if x['slot']>=0:assert y==x['y']
    return out
def report(rows,words):
    scores={m:macro(assess(rows,words,m))for m in ('canonical','alias')}
    oracle=macro(assess(rows,resolved(rows,words)))
    for z in EVALS:
        assert oracle[z]['F']==1 and scores['canonical'][z]['ordinary']==oracle[z]['all5']
    scores.update(oracle=oracle)
    return scores
def short(scores):
    return ' '.join(z+' '+' '.join('%.1f'%(100*scores['canonical'][z][k])for k in ('ordinary','edited','F','R','all5'))for z in EVALS)

if __name__=='__main__':
    for seed in SEEDS:
        for c in COHORTS:
            t=test(seed,c)
            for i in range(2):
                g=[x['y']if i==0 else x['alias'][0]for x in t]
                sc=report(t,g)
                assert all(sc['alias'if i else 'canonical'][z]['all5']==1 for z in EVALS)
            sc=report(t,[t[j-j%5]['y']for j in range(len(t))])
            assert all(sc['canonical'][z]['F']==0 and sc['canonical'][z]['R']==1 for z in EVALS)
            print(seed,c,short(sc))
    print('score checks ok')
