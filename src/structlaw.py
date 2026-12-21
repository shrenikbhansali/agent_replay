"""335. Hierarchical policy over feasible sets and complete typed oriented trees.
The extra path mass is a trainable planning rule. All scores use public data only.
"""
from structinputs import menus,files,ROOT,OUT,AREACODES,boards,load,stem,sha,read,write,network
from graph_engine import planner,route_path
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
from collections import Counter
import os,torch,sys,itertools,numpy as np,time
def deps():return files()+[ROOT/'src'/'structlaw.py']
def arrangements(meta,T):
    n=T['length'];names=meta['train']+meta['dev']
    area=AREACODES[meta['a']]
    b={**boards(area,'stream'),**boards(area,'dev')}
    assert list(b)==names
    slots=np.where(T['role']>0,np.cumsum(T['role']>0)-1,-1)
    nodes=[];labels=[];local=[];shapes=[];q=r=0;beg=[0];last=[0]
    for i,(key,board)in enumerate(b.items()):
        m=n[i]+4
        block=slots[q:q+m*m].reshape(m,m)
        assert np.array_equal(T['ID'][q:q+m*m].reshape(m,m),board.ids)
        z=menus(int(n[i]));mask=T['mask'][r:r+len(z)]
        z=z[mask];rows=np.arange(len(z))
        grid=np.full((len(z),8),-1,dtype=np.int64)
        grid[:,:n[i]]=block.diagonal()[z]
        nodes.append(grid);labels.extend([i]*len(z));local.append(z)
        shapes.append(block);q+=m*m;r+=len(mask)
        beg.append(beg[-1]+len(z));last.append(int(block.max()+1))
    assert q==len(slots)and r==len(T['mask'])
    return SimpleNamespace(names=names,boards=b,n=n,local=local,S=np.concatenate(nodes),rows=np.array(labels),begin=np.asarray(beg),grid=shapes,limit=np.array(last))
@lru_cache(maxsize=None)
def orders(n):
    h=np.array(list(itertools.permutations(range(n))),int)
    return h[:,:-1],h[:,1:]
def paths(grid):
    i,j=orders(len(grid))
    v=grid[i,j]
    return v[(v>=0).all(1)]
def details(grid):
    # The diagonal contains the node slot. It never counts as an edge.
    n=len(grid)
    d=grid.copy()
    np.fill_diagonal(d,-1)
    c=paths(d)
    a=(d>=0).astype(float)
    L=-(a+a.T);L[np.diag_indices_from(L)]=-L.sum(1)
    trees=int(round(np.linalg.det(L[1:,1:])))
    assert trees>=len(c) and trees>=1
    offset=np.log(trees/len(c))if len(c)>0 else 0.
    return c,float(offset)
def bonus(n):
    x=(n-4)/2.
    return np.broadcast_arrays(1.+0.*x,x)
def record(nodes,links):return [[int(i)for i,j in nodes],[[int(i),int(j)]for i,j in links]]
def take(x,ids):return np.where(ids>=0,x[ids],0.)
def select(board,grid,ns,scores,h):
    raw=take(scores,grid)
    ids=tuple(int(k)for k in ns)
    tree=planner(board,'typed_tree',ids).first(raw);assert tree is not None
    chain=route_path(board,ids,raw)
    if chain is not None:
        g=grid[np.ix_(ns,ns)]
        extra=details(g)[1]
        odds=h[0]+h[1]*(len(ns)-4.)/2.+extra
        if sum(raw[e]for e in chain)+np.logaddexp(0.,odds)>=sum(raw[e]for e in tree):
            tree=chain
    return record([(k,k)for k in ns],tree)
def propose(a,x,h,start,end):
    # Exact top feasible subset followed by its best path or tree. No search over future labels.
    s=take(x,a.S[a.begin[start]:a.begin[end]]).sum(1)
    result={}
    for i in range(start,end):
        key=a.names[i];p=a.begin[i:i+2]-a.begin[start]
        j=int(s[p[0]:p[1]].argmax())
        ns=a.local[i][j]
        result[key]=select(a.boards[key],a.grid[i],ns,x,h)
    return result
def arrays(a,lo,hi,plans):
    assert list(plans)==a.names[lo:hi]
    b=hi-lo
    subsets=a.S[a.begin[lo]:a.begin[hi]]
    group=a.rows[a.begin[lo]:a.begin[hi]]-lo
    selected=np.full((b,8),-1,int)
    edges=np.full((b,7),-1,int)
    adj=np.full((b,8,8),-1,int)
    fill=np.zeros_like(adj,bool)
    isline=[];r=[];chains=[];add=[];direct=[]
    for i,(key,(names,links))in enumerate(plans.items()):
        j=i+lo;grid=a.grid[j];m=len(names)
        assert names==sorted(set(names)) and m==a.n[j] and np.any(np.all(a.local[j]==names,axis=1))
        pairs=tuple(map(tuple,links))
        assert planner(a.boards[key],'typed_tree',names).valid(pairs)
        e=grid[np.ix_(names,names)].copy()
        np.fill_diagonal(e,-1)
        selected[i,:m]=np.diag(grid)[names]
        q=np.array([grid[x,y]for x,y in pairs])
        assert q.min()>=0
        edges[i,:m-1]=q
        adj[i,:m,:m]=e
        fill[i,0,m:]=True
        line=int(len(set(x for x,y in pairs))==m-1 and len(set(y for x,y in pairs))==m-1)
        L,offset=details(e)
        isline.append(line);add.append(offset)
        direct.append([1.,.5*(m-4.)])
        if len(L):
            assert np.any(np.all(np.sort(L,axis=1)==np.sort(q),axis=1))==bool(line)
            chains.append(np.pad(L,((0,0),(0,8-m)),constant_values=-1))
            r.extend([i]*len(L))
        else:assert not line
    return dict(subsets=subsets,group=group,selected=selected,edges=edges,adj=adj,fill=fill,
        isline=np.array(isline,float),paths=np.concatenate(chains)if chains else np.zeros((0,7),int),
        pathrow=np.asarray(r,int),add=np.asarray(add),direct=np.array(direct))
def positions(a,lo,hi,plans,device):
    return SimpleNamespace(**{k:torch.as_tensor(z,device=device)for k,z in arrays(a,lo,hi,plans).items()})
def tree_sum(x):
    # Stable evaluation of the cofactor by eliminating vertices of a weighted network.
    # For a i--j pair either orientation is allowed by the undirected skeleton.
    v=x+x.mT;s=0.
    for l in range(7,0,-1):
        a=v[:,l,:l]
        tot=a.sum(1)
        s=s+tot.log()
        v=v[:,:l,:l]+a[:,:,None]*(a/tot[:,None])[:,None,:]
    return s
def byrow(x,idx,b):
    # Empty rows have log mass -inf, giving exactly zero path probability.
    top=torch.full((b,),-torch.inf,device=x.device,dtype=x.dtype)
    top.scatter_reduce_(0,idx,x.detach(),reduce='amax')
    p=torch.zeros_like(top).scatter_add_(0,idx,(x-top[idx]).exp())
    return top+p.clamp_min(1.e-300).log()
def logprob(A,X,gamma):
    import torch.nn.functional as F
    b=len(A.adj)
    x=F.pad(X,(0,1))
    sn=x[A.subsets].sum(1)
    ln=x[A.selected].sum(1)-byrow(sn,A.group,b)
    extra=A.add+A.direct@gamma
    w=x[A.adj].masked_fill(A.adj<0,-torch.inf).exp()+A.fill
    lt=tree_sum(w)
    lp=byrow(x[A.paths].sum(1),A.pathrow,b)
    # torch.logaddexp has undefined gradients at both -inf. All tree masses here are positive.
    z=torch.logaddexp(lt,lp+extra)
    chosen=x[A.edges].sum(1)+A.isline*F.softplus(extra)
    le=chosen-z
    return ln+le,ln,le,z,lt,lp
def truth(meta,plans,split):
    # Only the verifier sees complete references. A request maps to at most one proposal.
    from graph_engine import references
    area=AREACODES[meta['a']]
    ref=references(area,split,boards(area,split))
    y=[]
    for u,(nodes,links)in plans.items():
        r=ref[u]
        y.append(float([(x,x)for x in nodes]==list(r['nodes'])and tuple(map(tuple,links))==r['links']))
    return np.array(y)
def test(a):
    v,T=load(a);g=arrangements(v,T)
    rng=np.random.default_rng(335)
    x=rng.standard_normal(g.limit[-1])*1.3
    count=0;gap=0.;tic=time.monotonic()
    for h in [np.array([1.,2.]),np.array([-8.,.1])]:
        y=propose(g,x,h,0,50)
        A=positions(g,0,50,y,'cpu')
        w=torch.tensor(x,requires_grad=True);p=torch.tensor(h,requires_grad=True)
        logp,ln,le,total,lt,lp=logprob(A,w,p)
        grad=torch.autograd.grad(logp.sum(),[w,p])
        assert logp.max()<1.e-9 and torch.isfinite(logp).all()and all(torch.isfinite(t).all()for t in grad)
        eps=1.e-5
        for _ in range(4):
            d=torch.tensor(rng.standard_normal(len(x)));z=torch.tensor(rng.standard_normal(len(h)))
            fd=(logprob(A,w+eps*d,p+eps*z)[0].sum()-logprob(A,w-eps*d,p-eps*z)[0].sum())/(2.*eps)
            gap=max(gap,abs((fd-grad[0]@d-grad[1]@z).item()))
        from scipy.special import logsumexp
        for j,(u,(ns,links))in enumerate(y.items()):
            if len(ns)>5:continue
            b=g.boards[u];grid=g.grid[j]
            Q=planner(b,'typed_tree',ns)
            trees=[e for e in itertools.combinations(Q.entries,len(ns)-1)if Q.valid(e)]
            path=[len(set(i for i,k in e))==len(set(k for i,k in e))==len(e)for e in trees]
            val=np.array([sum(x[grid[p]]for p in e)for e in trees])
            gap=max(gap,abs(float(logsumexp(val)-lt[j].item())))
            if any(path):
                bonus=h[0]+h[1]*(len(ns)-4.)/2.+np.log(len(trees)/sum(path))
                val+=np.array(path)*np.logaddexp(0.,bonus)
            gap=max(gap,abs(float(logsumexp(val)-total[j].item())))
            k=trees.index(tuple(map(tuple,links)))
            gap=max(gap,abs(val[k]-max(val)))
            z=take(x,g.S[g.begin[j]:g.begin[j+1]]).sum(1)
            gap=max(gap,abs(float(val[k]-logsumexp(val)+max(z)-logsumexp(z)-logp[j].item())))
            count+=len(trees)
    assert gap<1.e-6,(count,gap)
    print('verified',a,len(v['train']),len(v['dev']),len(g.S),count,gap,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    for a in sys.argv[1]:test(a)

