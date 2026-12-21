"""Use the hidden pilot to select among frozen rankings before any pending grades."""
from order434 import ROOT,OUT,PRIMARY,DIR,ELECTIONS,CELLS,RANKS,name,file,sealed,read,write,sha,identifiers
from credit432 import group,receipts,marks,csvfile
from pending431 import bound,threshold
from rank433 import segments,combined,cutoff,tail,penalty,np,Fraction,lru_cache
import time,sys,os
def proof():
    h=read(ELECTIONS/'decided.json')
    assert h['order']==sealed()and h['receipts']==receipts()and h['src']==marks()
    return identifiers()|{'choose434.py':sha(ROOT/'src'/'choose434.py'),
        'trial':sha(ELECTIONS/'decided.json'),'orders':h['order'],'pending431.py':sha(ROOT/'src'/'pending431.py')}
def key(rank,variant):return rank+'__'+variant
def storepath(s,k,w):return DIR/('vote_'+name(s,k,w)+'.json')
def prepare(g,z,skill):
    n=g.n
    values=np.asarray(z['values'],float)
    order=np.asarray(z['order'],int)
    types=np.asarray(z['skill'],int)if skill else np.zeros(len(values),int)
    assert len(values)==len(order)==len(types)==len(g.r['ids'])
    assert np.array_equal(np.sort(order),np.arange(len(order)))and (np.diff(values[order])<=0).all()
    available=np.r_[g.eligible,np.zeros(len(order)-n,bool)]
    J=order[available[order]]
    votes=np.zeros(n,int)
    votes[g.eligible]=np.where(g.votes<0,0,1-2*g.votes)
    return values,order,types,J,votes[J]
@lru_cache(None)
def bonf(n):
    alpha=Fraction(1,20*n)
    c=1;charges=[0]
    for j in range(1,n+1):
        if bound(j,c)>alpha:c+=1
        assert bound(j,c)<=alpha
        charges.append(c-1)
    return np.array(charges)
def cutrule(values,order,types,J,votes,q):
    # A cutoff is the last admitted score with the registered hash tie breaker.
    # Apply it to every pair, including development, without inspecting a new label.
    cuts={}
    for j in J[q]:
        cuts[int(types[j])]=int(j)
    pos=np.empty(len(order),int);pos[order]=np.arange(len(order))
    use=np.zeros(len(order),bool)
    for g,i in cuts.items():use|=(types==g)&(pos<=pos[i])
    assert np.array_equal(use[J],q)
    return use,cuts
def route(z,g,mode):
    values,order,types,J,votes=prepare(g,z,mode.startswith('group'))
    n=len(J)
    if mode=='bonf':
        a=bonf(n)
        S=np.r_[0,votes.cumsum()]
        k=int(np.argmax(S-a))
        q=np.arange(n)<k;s=int(S[k])
        p=min(1,n*bound(k,s));crit=int(a[k])+1
        assert (s>=crit)==(p<=Fraction(1,20))
        panels=[dict(group=0,n=n,positive=int(sum(values[J]>0)),L=-1,k=k,score=s,charge=int(a[k]))]
        out=dict(D=n,options=n+1,cut=1,penalty=int(a[k]),raw=s,lower=s-int(a[k]),
                 affirm=int(s>=crit),p=float(p),n=k,delayed=int((q&(votes==0)).sum()))
        out['across']=int(p<=Fraction(1,60))
    else:
        chosen,q,panels,out=segments(values[J],votes,types[J],mode.split('_')[-1])
        pm=combined([(p['n'],p['L'])for p in panels])
        out['across']=int(out['raw']-out['penalty']>=cutoff(pm,Fraction(1,60)))
    actions,cuts=cutrule(values,order,types,J,votes,q)
    assert int((actions[:g.n]&g.T).sum())==out['delayed']
    assert out['affirm']==int(out['lower']>0)
    return dict(summary=out,panels=panels,cuts={str(t):i for t,i in cuts.items()},switch=np.flatnonzero(actions).tolist())
def compute(g):
    z=read(file(g.s,g.k,g.w));assert z['ids']==g.r['ids']and list(z['panels'])==list(RANKS)
    results={}
    for r,v in z['panels'].items():
        assert np.array_equal(np.array(v['values'])>0,g.r['deploy'][r])
        modes=['line','flat']
        if r==PRIMARY:modes+=['bonf','group_line','group_flat']
        for t in modes:
            results[key(r,t)]=route(v,g,t)
    return results
def main():
    os.umask(0o077);params=proof()
    out={};rows=[]
    clock=time.monotonic()
    for s,k,w in CELLS:
        g=group(s,k,w)
        z=compute(g)
        sig=storepath(s,k,w)
        if sig.exists():assert read(sig)==z
        else:write(sig,z)
        out[name(s,k,w)]=sha(sig)
        for policy,d in z.items():
            rows.append(dict(size=s,seed=k,way=w,policy=policy,**d['summary']))
        print('sealed',s,k,w,round(time.monotonic()-clock,1),z[key(PRIMARY,'line')]['summary'],flush=True)
    csvfile(DIR/'decisions.csv',rows)
    print('announced',len(rows),write(DIR/'elected.json',dict(files=params,hashes=out,csv=sha(DIR/'decisions.csv'))))
if __name__=='__main__':main()

