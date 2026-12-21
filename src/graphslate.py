"""332. Build constrained plans and reusable priority channels without any private tool subsets."""
from agent_signals import normalize
from graph_store import mixed,canonical,centers,alternatives
from graph_baseline import lexical
from graph_engine import AREACODES,ROOT,OUT,boards,planner,route_path,scores,paths,read
from bridge_fit import similarity
from shop_world import write,sha
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np,sys,os,math,itertools,time
K=8
def files():return [ROOT/'src'/p for p in ['graphslate.py','graph_store.py','graph_baseline.py','graph_tasks.py','graph_engine.py','graph_split.py','graph_public.py','agent_signals.py','bridge_fit.py']]+[ROOT/'notes'/'332_slate_pre.md']
def locate(m,b):return OUT/('slate332_'+m+'_'+b)
def pathlike(z):
    return len(set(i for i,j in z))==len(set(j for i,j in z))==len(z)
def make(b,s,limit=4,top=2):
    for z in planner(b,'node').top(s,limit):
        n=[i for i,j in z]
        h=planner(b,'typed_tree',n);t=h.top(s,top)
        if not t:continue
        links=route_path(b,n,s)
        if links is not None:yield z,links
        for y in t:
            if y!=links:yield z,y
def menu(b,R):
    # Preserve at least one candidate from each source when possible.
    U=[list(make(b,r,5))for r in R]
    ordered=[];best=[u[0]if u else None for u in U]
    def add(x):
        if x is not None and x not in ordered and len(ordered)<K:ordered.append(x)
    for y in best:add(y)
    for row in itertools.zip_longest(U[0][1:],U[0][2:],U[1][1:],U[2][1:]):
        for pair in row:add(pair)
        if len(ordered)>=K:break
    # Cover disconnected menus too. For short slates this exhausts node subsets and enough trees.
    if len(ordered)<K:
        for y in make(b,R[0],math.comb(len(b.menu),b.n),K):
            add(y)
            if len(ordered)>=K:break
    for nodes,links in ordered:
        assert planner(b,'node').valid(nodes) and planner(b,'typed_tree',[i for i,j in nodes]).valid(links)
    assert ordered and len(set(ordered))==len(ordered)<=K
    ranks=[{v:j for j,v in enumerate(u)}for u in U]
    return ordered,ranks,best
def structure(b,nodes,links):
    left=Counter(i for i,j in links);right=Counter(j for i,j in links)
    k=b.n
    return [float(pathlike(links)),len(left)/k,len(right)/k,
        max(left.values())/k,max(right.values())/k,sum(1 for x in left if x in right)/k]
def cues(b,S,nodes,links):
    f=[S[e]for e in nodes];g=[S[e]for e in links]
    remaining=[S[i,i]for i in range(len(S))if (i,i)not in nodes]
    others=[S[i,j]for i,_ in nodes for j,_ in nodes if i!=j and b.valid[i,j]and (i,j)not in links]
    a=min(f)-max(remaining)
    z=min(g)-max(others)if others else 0.
    return [sum(f)/len(f),min(f),max(f),a,float(a>=0.),sum(g)/len(g),min(g),max(g),z,float(z>=0.),float(not others)]
def describe(b,R):
    options,ranks,leaders=menu(b,R)
    n=len(options)
    U=[];prior=[];address=[];terms=[]
    M=len(b.menu)
    for a,(nodes,links)in enumerate(options):
        rules=structure(b,nodes,links)
        for j,v in enumerate(R):
            e=ranks[j].get((nodes,links),1000)
            rules.extend([float(e==0),float(e==1),float(e<=3),float(e<100),1./(1.+e)])
            rules.extend(cues(b,v,nodes,links))
        U.append(rules+[x/np.sqrt(b.n)for x in rules])
        # The first blended path has a modest prior vote. The rest fall with the beam rank.
        prior.append(.26/(1.+ranks[0].get((nodes,links),K))+.10*float(leaders[1]==(nodes,links))+.04*float(leaders[2]==(nodes,links)))
        term=[i*M+j for i,j in nodes+links];ids=[int(b.ids[i,j])for i,j in nodes+links]
        assert len(term)==len(set(term))==len(set(ids))==2*b.n-1
        terms.append(term+[-1]*(15-len(term)));address.append(ids+[-1]*(15-len(ids)))
    leaders=[options.index(w)if w is not None else -1 for w in leaders]
    return options,np.array(U,float),np.asarray(prior),np.array(terms),np.array(address),leaders
def src(m,b):
    area=AREACODES[b];data=scores('olmo'+m,area)
    train=boards(area,'stream');dev=boards(area,'dev')
    assert not set(train)&set(dev)
    y={u:data[t,u]for t,rows in [('stream',train),('dev',dev)]for u in rows}
    return train,dev,y
def run(m,b):
    tic=time.monotonic()
    area=AREACODES[b]
    train,dev,raw=src(m,b)
    assert len(train)+len(dev)==len(raw)
    head=locate(m,b)
    assert not head.with_suffix('.json').exists()
    allb=dict(**train,**dev)
    keys=[normalize(k.q)for k in allb.values()]
    q=len(train);K0,H=similarity(keys[:q],keys[q:])
    rows={};vals={k:[]for k in ['clauses','prior','terms','ids','first']};rawsig={}
    for j,(u,board)in enumerate(allb.items()):
        detail=lexical(board,area)
        R=[mixed(raw[u],detail),centers(raw[u]),centers(detail)]
        opts,*scores0=describe(board,R)
        rows[u]=opts
        for k,w in zip(vals,scores0):
            if k!='first'and len(w)<K:w=np.concatenate((w,np.repeat(w[:1],K-len(w),axis=0)))
            vals[k].append(w)
        if (j+1)%400==0:print('proposed',m,b,j+1,round(time.monotonic()-tic,3),flush=True)
    out={k:np.array(v)for k,v in vals.items()}
    out.update(gram=np.concatenate([K0,H]),counts=np.array(list(map(len,rows.values()))),length=np.array([u.n for u in allb.values()]))
    path=head.with_suffix('.npz')
    np.savez_compressed(path,**out)
    d=dict(m=m,b=b,job=os.environ['SLURM_JOB_ID'],train=list(train),dev=list(dev),data=sha(path),names=list(board.names),
        hash={p.name:sha(p)for p in files()+paths(area)},actions=rows,elapsed=time.monotonic()-tic)
    print('published',m,b,len(train),len(dev),len(board.names),Counter(out['counts'][:q]),Counter(out['counts'][q:]),
        (out['first']<0).sum(0),round(d['elapsed'],2),write(head.with_suffix('.json'),d),flush=True)
def load(m,b):
    d=locate(m,b)
    z=read(d.with_suffix('.json'));p=d.with_suffix('.npz')
    assert z['m']==m and z['b']==b and sha(p)==z['data']
    area=AREACODES[b]
    for v in files()+paths(area):assert z['hash'][v.name]==sha(v)
    with np.load(p,allow_pickle=False)as t:A=dict(t.items())
    assert z['train']+z['dev']==list(z['actions'])and np.array_equal(A['counts'],list(map(len,z['actions'].values())))
    return z,A
if __name__=='__main__':run(*sys.argv[1:])

