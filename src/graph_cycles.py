"""Closed-walk extraction for 279. Use independent checks of flow, switch costs and comparison groups."""
import sys,numpy as np
from collections import Counter,defaultdict
from agent_signals import inputs,addresses,problem
from graph_store import recover,logfile
from graph_public import AREACODES
from graph_engine import scores,OUT
from graph_tasks import sha,write,read
from pathlib import Path
EPS=1.e-8
MODES=['node','typed_tree']
POLICIES=('uniform','ce','hard','marginal','cycle','local','joint')
def memory(policy):return policy in ('local','joint')
def grouping(policy):return policy in ('cycle','joint')
def transitions(f,p,k):
    # Transportation at each action. First match equal addresses, then connect surplus to deficit.
    incoming=defaultdict(list);outgoing=defaultdict(list)
    for e in np.flatnonzero(f>EPS):
        incoming[p.pos[e]].append(int(e))
        outgoing[p.neg[e]].append(int(e))
    assert set(incoming)==set(outgoing)
    graph=defaultdict(Counter)
    def join(l,r):
        while l and r:
            a,u=l.pop();b,v=r.pop()
            assert p.pos[a]==p.neg[b]
            graph[a][b]+=min(u,v)
            if u>v+EPS:l.append((a,u-v))
            if v>u+EPS:r.append((b,v-u))
    for v in sorted(incoming):
        first=defaultdict(list);second=defaultdict(list)
        for a in incoming[v]:first[k[a]].append((a,f[a]))
        for b in outgoing[v]:second[k[b]].append((b,f[b]))
        left=[];right=[]
        for i in sorted(set(first)|set(second)):
            join(first[i],second[i])
            left+=first[i];right+=second[i]
        join(left,right)
        assert not left and not right
    return graph
def split(graph):
    # Each pass consumes at least one transition. Prune zero-mass rows.
    while graph:
        start=next(iter(graph))
        seen={};seq=[]
        u=start
        while u not in seen:
            seen[u]=len(seq);seq.append(u)
            u=next(iter(graph[u]))
        walk=seq[seen[u]:]
        route=list(zip(walk,walk[1:]+walk[:1]))
        mass=min(graph[i][j]for i,j in route)
        for i,j in route:
            graph[i][j]-=mass
            if graph[i][j]<EPS:
                del graph[i][j]
                if not graph[i]:del graph[i]
        yield walk,mass
def decompose(p,raw,key,B,margin=.5):
    h=p.gaps(raw,margin)
    fit=p.flow(raw,key,B,margin)
    k=np.array([key.k(u)for u in p.uids])[p.cases]
    T=transitions(fit.flow,p,k)
    flows=np.zeros_like(fit.flow)
    value=0.;walks=[]
    for w,f in split(T):
        assert len(w)>1 and len(w)==len(set(w))
        assert np.array_equal(p.pos[w],np.roll(p.neg[w],-1))
        sw=int((k[w]!=np.roll(k[w],-1)).sum())
        profit=h[w].sum()-2*B*sw
        assert profit>=-1e-6,(profit,h[w].sum(),sw)
        flows[w]+=f
        value+=profit*f
        walks.append(dict(group=w,fee=float(2*B*sw),profit=float(profit),mass=float(f)))
    assert np.allclose(flows,fit.flow,atol=1.e-6)and abs(fit.value-value)<1e-5,(value,fit.value)
    return walks,fit
def pack(groups,n,B,rng):
    m=np.asarray([g['mass']for g in groups])
    lengths=np.asarray([len(g['group'])for g in groups])
    keep=lengths<=B
    cover=float((m[keep]@lengths[keep])/(m@lengths))
    assert cover>0
    weights=m*keep;weights/=weights.sum()
    Z=[1.]
    probs=[None]
    for r in range(1,B+1):
        v=weights*np.array([Z[r-k]if k<=r else 0. for k in lengths])
        Z.append(v.sum());probs.append(v/max(v.sum(),1.e-300))
    assert Z[B]>1.e-12,(B,lengths,Z)
    seen=set()
    schedule=[]
    for _ in range(n):
        left=B;idx=[]
        while left>0:
            j=int(rng.choice(len(groups),p=probs[left]))
            seen.add(j);idx.append(j)
            left-=len(groups[j]['group'])
        assert left==0
        schedule.append(idx)
    used=sum(m[i]*lengths[i] for i in seen)/(m@lengths)
    return schedule,cover,float(used)
def weights(p,raw,method):
    if method in ('ce','uniform'):return p.within()
    if method=='hard':return p.worst(p.gaps(raw),False)
    raise ValueError(method)
def program(p,raw,adr,method,n,size,seed):
    rng=np.random.default_rng(seed)
    if method in ('ce','uniform','hard'):
        w=weights(p,raw,method)
        arc=rng.choice(len(w),size=(n,size),replace=True,p=w/w.sum())
        rows=[[dict(group=[int(i)],fee=0.)for i in row]for row in arc]
        return rows,dict(cover=1.,used=float(np.unique(arc).size/np.count_nonzero(w)))
    B=.5 if memory(method)else 0.
    walks,fit=decompose(p,raw,adr,B)
    schedule,cover,used=pack(walks,n,size,rng)
    sel=[[dict(group=walks[i]['group'],fee=walks[i]['fee'])for i in row]for row in schedule]
    stats=dict(cover=cover,used=used,walks=len(walks),mass=float(fit.flow.sum()),cost=float(fit.value),maxlen=max(len(g['group'])for g in walks))
    return sel,stats
def schedule(bs,raw,plans,method,steps,batch,seed):
    assert steps%2==0
    adr=addresses(plans,bs,64 if memory(method)else 0)
    batches=[None]*steps;stats=[]
    for j,mode in enumerate(MODES):
        p=problem(bs,plans,mode)
        z,info=program(p,raw,adr,method,steps//2,batch,seed+7829*j)
        stats.append(dict(mode=mode,**info))
        for t,idx in enumerate(z):
            pairs=[p.pairs[h]for g in idx for h in g['group']]
            groups=[[len(g['group']),g['fee']]for g in idx]
            assert len(pairs)==sum(u for u,v in groups)==batch
            batches[2*t+j]=dict(mode=mode,pairs=pairs,groups=groups)
    return batches,stats
def path(model,a,method,seed=279,src='both',version='s'):
    return OUT/f'study279_{model}_{a}_{method}_{src}_{version}_{seed}.json'
def init(m,a,seed=279,src='both',version='s'):
    model='olmo'+str(m)
    area=AREACODES[a]
    bs=inputs(area,('stream',));y=recover(model,a,src)
    f=scores(model,area)
    raw={u:f['stream',u]for u in y}
    assert set(y)<=set(bs) and set(y)==set(raw)
    prior={}
    for method in POLICIES:
        batches,stats=schedule(bs,raw,y,method,96,16,seed)
        info=dict(model=model,area=a,src=src,seed=seed,method=method,log=sha(logfile(model,a,src)),
                  steps=96,batch=16,stats=stats,batches=batches)
        if method in ('ce','cycle','joint'):
            control={'ce':'uniform','cycle':'marginal','joint':'local'}[method]
            assert batches==prior[control]
        prior[method]=batches
        write(path(model,a,method,seed,src,version),info)
        print(model,a,method,len({u for row in batches for u,i,j in row['pairs']}),stats,flush=True)
if __name__=='__main__':init(int(sys.argv[1]),sys.argv[2],*(list(map(int,sys.argv[3:4]))+sys.argv[4:]))
