"""428. The two closest public plans under the hierarchical decision rule. No references."""
from structmodel import ROOT,OUT,sha,read,write,sources,stem,public,variants,propose
from structlaw import take,details,select,record,positions
from graph_engine import planner
from types import SimpleNamespace as NS
import sys,itertools,math,os,gc,collections,numpy as np,torch
HERE=OUT/'duel428'
RATES=(50,80,95)
REPS=tuple(range(12))
def files():
    return list(dict.fromkeys(sources()+[ROOT/'src'/'board428.py',ROOT/'notes'/'428_tool_pre.md']))
def tags(a):
    return {p.name:sha(p)for p in files()+[stem(a).with_suffix('.json')]}
def menu_path(m,a):return HERE/f'menu_{m}_{a}.json'
def chain(G):
    return len(set(i for i,j in G))==len(G)==len(set(j for i,j in G))
def orient(a,i,plan):
    grid=a.grid[i];node,edges=plan
    return [int(grid[j,j])for j in node],[int(grid[x,y])for x,y in edges]
def rows(a,i,p,h,x):
    nodes,edges=orient(a,i,p)
    L=a.grid[i][np.ix_(p[0],p[0])]
    bonus=np.logaddexp(0.,h[0]+h[1]*(len(nodes)-4)/2.+details(L)[1])
    return float(sum(x[nodes])),float(sum(x[edges])+chain(p[1])*bonus)
def pair(a,i,x,h,prior):
    """The incumbent is selected by the original solver, including its tie-breaking."""
    u=a.names[i];board=a.boards[u];grid=a.grid[i]
    choices=a.local[i];c=take(x,a.S[a.begin[i]:a.begin[i+1]]).sum(1)
    top=np.argsort(-c,kind='stable');ns=prior[0]
    assert list(choices[top[0]])==ns
    A,B=rows(a,i,prior,h,x)
    assert abs(A-c[top[0]])<1.e-9
    candidates=[]
    if len(top)>1:
        k=top[1];other=select(board,grid,choices[k],x,h)
        assert other[0]!=ns
        candidates.append((A-c[k],'tools',other))
    tree=planner(board,'typed_tree',ns);raw=take(x,grid)
    alt=tree.top(raw,2)
    # The best raw tree that differs from the current selection, plus the best
    # distinct path. Their union contains a best distinct plan after the path bonus.
    g=grid[np.ix_(ns,ns)];P,offset=details(g)
    key=tuple(map(tuple,prior[1]))
    if len(P):
        edge_id=tuple(sorted(int(grid[s,t])for s,t in key))
        val=x[P].sum(1);same=(np.sort(P,axis=1)==edge_id).all(1)
        if (~same).any():
            k=int(np.argmax(np.where(same,-np.inf,val)))
            loc={int(grid[e]):e for e in tree.entries}
            alt.append(tuple(sorted(loc[int(j)]for j in P[k])))
    for ar in sorted(set(alt)):
        if ar==key:continue
        assert tree.valid(ar)
        v=sum(raw[t]for t in ar)
        if chain(ar):v+=np.logaddexp(0.,h[0]+h[1]*(len(ns)-4)/2.+offset)
        other=record([(j,j)for j in ns],ar)
        candidates.append((B-v,'links',other))
    if not candidates:return dict(A=prior,B=prior,kind='only',offset=0.,gap=0.)
    gap,kind,other=min(candidates)
    assert gap> -1.e-9 and prior!=other,(u,gap,kind)
    return dict(A=prior,B=other,kind=kind,offset=float(offset),gap=float(max(0.,gap)))
def design(a,menu):
    n=len(a.names);idx=[[],[]];weights=[];extra=[];eligible=[]
    # Coefficients for the score of B minus A, with sentinel padding at a zero slot.
    for i,u in enumerate(a.names):
        v=menu[u];k=v['kind']
        diff=0
        for j,p in enumerate(('A','B')):
            f,g=orient(a,i,v[p])
            cols=f if k=='tools'else g
            assert k in ('tools','links','only')and min(cols)>=0
            idx[j].append(cols+[-1]*(8-len(cols)))
            if k=='links':diff+=(2*j-1)*int(chain(v[p][1]))
        eligible.append(k!='only')
        weights.append(diff);extra.append([1.,(len(v['A'][0])-4)/2.,v['offset']])
    return NS(ix=np.array(idx,int),coef=np.array(weights),extra=np.asarray(extra),valid=np.array(eligible,bool))
def margin(d,x,h):
    f=d.extra;m=np.r_[np.asarray(x),0.]
    delta=m[d.ix].sum(-1)
    r=delta[1]-delta[0]+d.coef*np.logaddexp(0.,f[:,:2]@h+f[:,2])
    assert np.isfinite(r).all() and np.all(r[~d.valid]==0.)
    return r
def pick(d,x,h):
    # Fixed tie tolerance for comparable replays on CPU and GPU.
    return (margin(d,x,h)>1.e-7).astype(np.int64)
def make(m,a):
    b=public(m,a)
    p=propose(b.u,b.initial,b.primary,0,b.total)
    menu={u:pair(b.u,i,b.initial,b.primary,p[u])for i,u in enumerate(b.u.names)}
    d=design(b.u,menu)
    assert not pick(d,b.initial,b.primary).any()
    prior=margin(d,b.initial,b.primary)
    assert max(abs(prior[i]+row['gap'])for i,row in enumerate(menu.values()))<1.e-8
    # Independent typed tree and path validity checks, including singletons.
    for col in ('A','B'):
        for i,(u,item)in enumerate(menu.items()):
            nodes,edges=item[col]
            board=b.u.boards[u]
            assert len(nodes)==board.n and nodes==sorted(set(nodes))
            assert planner(board,'typed_tree',nodes).valid(tuple(map(tuple,edges)))
            assert (item['A']==item['B'])==(item['kind']=='only')
    file=menu_path(m,a)
    doc=dict(files=tags(a),cert=b.cert,m=m,a=a,menu=menu,train=b.z['train'],dev=b.z['dev'])
    if file.exists():assert read(file)==doc
    else:write(file,doc)
    for part in ('train','dev'):
        print('public pairs',m,a,part,len(doc[part]),collections.Counter(menu[u]['kind']for u in doc[part]),flush=True)
    print('saved',m,a,sha(file),flush=True)
def get(m,a):
    z=read(menu_path(m,a))
    assert m==z['m']and a==z['a']and z['files']==tags(a)
    assert z['train']+z['dev']==list(z['menu'])
    return z
if __name__=='__main__':
    torch.set_num_threads(3)
    for m in ('7','1'):
        for a in ('h','m'):
            make(m,a);gc.collect()

