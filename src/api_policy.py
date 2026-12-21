"""Allocate at most one page and one retrieval. Inputs are visible names and past verified self-tests only."""
import numpy as np
from collections import Counter,defaultdict
import itertools
from api_stream import counts_by_name
CONTEXT=('plain_bare','plain_page','recall_bare','recall_page')
# Each action consists of giving (neither=0, first=1, second=2) a page and similarly a lookup.
CHOICES=tuple(itertools.product(range(3),repeat=2))
def indexes(d,r):
    return (int(d==1)+2*int(r==1),int(d==2)+2*int(r==2))
INDICES=np.array([indexes(d,r)for d,r in CHOICES]).T
def weights(i):
    if isinstance(i,tuple):i=CHOICES.index(i)
    out=np.zeros(9)
    out[i]=1
    return out
def probs(options):
    assert options
    return sum(weights(k)for k in options)/len(options)
def estimates(bank,audit,names,prior=6.):
    freq=Counter(r['name']for r in bank.values())
    rates=counts_by_name(audit)
    general=np.mean([[r[k]for k in CONTEXT]for r in audit],0)
    p={}
    for name in names:
        a=rates[name];n=a['seen']
        obs=np.array([a['bare'],n-a['ground'],a['recall'],a['recall_page']])
        u=(prior*general+obs)/(n+prior)
        if not freq[name]:
            # With no local example assume a weak cold-start prior for the naming convention.
            # A retrieval with no local example is physically identical to the plain context.
            u[0]=min(.10,u[0])
            u[2:]=u[:2]
        p[name]=u
    return p,freq
def compile_actions(names,est,freq):
    a,b=names
    rare=1 if freq[a]<=freq[b]else 2
    cold=1 if not freq[a]or freq[b]else 2
    i,j=INDICES
    scores=est[a][i]*est[b][j]
    def take(pages=1,reads=1,split=False):
        ok=np.array([int(bool(d))<=pages and int(bool(r))<=reads and (not split or (r and d and d!=r))for d,r in CHOICES],bool)
        # Prefer fewer interventions for an exact tie.
        return weights(int(np.argmax(np.where(ok,scores,-1.))))
    return dict(none=weights((0,0)),first=weights((1,0)),second=weights((2,0)),uniform=probs([(1,0),(2,0)]),
        rare=weights((rare,0)),cold=weights((cold,0)),pick=take(1,0),retrieve=take(0,1),
        cross=weights((1,2)),reverse=weights((2,1)),shuffle=probs([(1,2),(2,1)]),
        rare_cross=weights((rare,3-rare)),cold_cross=weights((cold,3-cold)),split=take(split=True),
        independent=weights((CHOICES[np.argmax(take(1,0))][0],CHOICES[np.argmax(take(0,1))][1])),
        joint=take())
def tests():
    assert len(set(tuple(x)for x in INDICES.T))==9
    for a,b in CHOICES:
        i,j=indexes(a,b)
        assert (i&j)==0
        assert ((i|j)&1)==bool(a) and ((i|j)&2)==2*bool(b)
    p={'a':np.array([0,.9,.7,.95]),'b':np.array([.4,.8,.6,.9])}
    d=compile_actions(('a','b'),p,Counter())
    assert tuple(np.argwhere(d['joint']).flatten())==(CHOICES.index((2,1)),)
    for name,v in d.items():assert np.isclose(v.sum(),1)and v.min()>=0
    print('policy checks passed')
if __name__=='__main__':tests()
