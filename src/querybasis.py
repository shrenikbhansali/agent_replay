"""353. Inspectable SQL clauses and scores for all available procedures. No oracle data."""
import agent_signals
from graph_tasks import normalize
from bridge_fit import similarity
from drafts import ROOT,HOME,read,write,sha,public
from draftcheck import choices
from draftexec import observations
import draftreader,reviewread,reviewcheck
from pathlib import Path
from scipy.linalg import cholesky,solve_triangular
from types import SimpleNamespace
import numpy as np,sys,time,collections,json,re,math
def directory(m,count):return HOME/f'policy353_{m}_{count}'
def files(m,count):
    return (draftreader.source(m)if count==4 else reviewread.source(m))+[ROOT/'src'/p for p in (
        'graph_tasks.py','bridge_fit.py','agent_signals.py','querybasis.py')]+[ROOT/'notes'/'353_query_pre.md']
def setup(m,count):
    if count==4:return public(),choices(m),observations(m),*draftreader.load(m)
    assert count==6
    return reviewread.load(m)
def raw(m,count):
    if count==4:return public(),choices(m),observations(m)
    assert count==6
    return reviewcheck.data(m)
def pieces(n):return [int(x[-1]+1)for x in np.array_split(np.arange(n),8)]
ALIGN=[
(r'how many|number of|counts?|quantity',r'count'),
(r'mean|average|avg',r'avg'),
(r'total|sum|combined',r'sum|total'),
(r'maximum|highest|largest|biggest|most|last|latest|greatest|top|longest|oldest',r'max|desc'),
(r'minimum|lowest|smallest|least|fewest|earliest|youngest|shortest',r'min|asc'),
(r'different|distinct|unique',r'distinct'),
(r'order(?:ed)?|sort(?:ed)?|descending|ascending|alphabetical(?:ly)?|increas(?:e|ing)|decreas(?:e|ing)|rank(?:ed|ing)?',r'order by'),
(r'top|bottom|most|least|fewest|longest|highest|largest|biggest|smallest|lowest|first|last|latest|youngest|oldest',r'limit'),
(r'each|every|per|group(?:ed)? by',r'group by'),
(r'contains?|start(?:s|ing)? with|end(?:s|ing)? with|begin(?:s|ning)? with|includes?',r'like'),
(r'without|never|not|no|except|neither',r'not|except|null'),
(r'both|and|as well as',r'intersect|and'),
(r'or|either',r'or|union'),
(r'between|from [0-9]+ to',r'between'),
(r'at least|over|more than|less than|greater than|above|below|at most|fewer than',r'having|where'),
(r'name|names',r'name|names'),
(r'where|who|which|what',r'where'),
(r'all (?:info|information|details|columns|data)',r'select allcolumns')]
ALIGN=[(re.compile(r'\b(?:'+a+r')\b'),re.compile(r'\b(?:'+b+r')\b'))for a,b in ALIGN]
def qinfo(q):
    clean=normalize(q)
    words=clean.split()
    a=np.array([bool(x.search(clean))for x,y in ALIGN],float)
    o=np.array([a[6],a[7],a[3],a[4],a[0],a[8],a[1],len(words)/20,1.],float)
    assert words
    return a,o,set(words)
def rules(qdata,s,idx,meta,groups,misc,ctx):
    a,g,words=qdata;z=normalize(s.replace('*',' allcolumns '))
    t=z.split();tokens=set(t)
    b=np.array([bool(y.search(z))for x,y in ALIGN],float)
    dup=[int(x.count(x[idx]))for x in groups]
    k,nt,r,c=meta;assert k=='ok'
    n=len(groups[0]);valid=n-groups[0].count(-1)
    dep=ctx[idx]
    digits={w for w in words if w.isdigit()}
    case=[r==0,r==1,r>1,c==1,c>2,r>100,nt==1,nt>1,
          len(words&tokens)/max(1,len(words)),len(words&tokens)/max(1,len(tokens)),
          bool(digits),len(digits&tokens)/max(1,len(digits)),
          t.count('select')>1,t.count('join')>0,t.count('join')>1,
          'where'in tokens,'having'in tokens,'limit'in tokens,'allcolumns'in tokens,
          'order by'in z,('offset'in tokens),("'"in s or '"'in s),'>='in s,'<='in s,'!='in s or '<>'in s,
          math.log1p(r)/7,math.log1p(c)/3,len(t)/40,len(s)/256,
          dup[0]/n,dup[1]/n,dup[0]>1,dup[0]==valid,dup[0]!=dup[1],dup[0]/valid,
          valid/n,valid==1,valid==n,len(set(groups[0])-{-1})/n,
          dep,misc['eos'],misc['how']=='block',misc['out']/160]
    return np.concatenate([a,b,a*b,a*(1-b),(1-a)*b,case])
def public_matrix(v,x,o,ids,width):
    uids=v['stream']+v['dev'];n=len(v['stream'])
    assert len(set(uids))==len(uids)==len(v['work'])
    Q=[];tokens=[];refs=[];gate=[];groups=[];I=[];J=[];base=[]
    for i,u in enumerate(uids):
        w=v['work'][u];f=qinfo(w['q']);gate.append(f[1])
        g=o[u]['group']
        assert len(g[0])==len(g[1])==width
        groups.append(g)
        ctx=[False]*width
        if 'base'in w:
            j=w['base'];ctx[4]=o[u]['meta'][j][0]!='ok'
        else:j=1
        base.append(j)
        for idx,k in enumerate(w['actions']):
            z=x[k]
            tokens.append([z['inp'],z['out']])
            hid=ids[u][idx]
            if hid<0:
                assert g[0][idx]==g[1][idx]==-1
                continue
            assert g[0][idx]>=0 and g[1][idx]>=0
            I.append(i);J.append(idx);refs.append(hid)
            Q.append(rules(f,z['sql'],idx,o[u]['meta'][idx],g,z,ctx))
    stats=dict(gate=np.asarray(gate),I=np.asarray(I),J=np.asarray(J),idx=np.asarray(refs),
        groups=np.asarray(groups),rule=np.stack(Q),token=np.asarray(tokens).reshape(len(uids),width,2),base=np.array(base))
    return uids,n,stats
def readout(H,L,idx,train):
    vecs=H[idx[train]].astype(np.float64)
    mu=vecs.mean(0);sig=float(np.sqrt(np.mean(np.sum((vecs-mu)**2,1))))
    z0=L[idx[train]].astype(np.float64)
    return mu,sig,float(z0.mean()),float(z0.std())
def memory(v,ids,n):
    q=[normalize(v['work'][u]['q'])for u in ids]
    G,Q=similarity(q[:n],q[n:])
    assert np.allclose(np.diag(G),1.)
    R=cholesky(G+np.eye(n)*1.e-7,lower=True)
    Y=solve_triangular(R,Q.T,lower=True).T
    return np.vstack([R,Y])
def prepare(m,width):
    start=time.monotonic();p=directory(m,width)
    v,x,o,r,H,L,B,w,origin=setup(m,width)
    names,n,s=public_matrix(v,x,o,r,width)
    print('checking',m,width,H.shape,len(s['idx']),round(time.monotonic()-start,1),flush=True)
    assert set(s['idx'])==set(range(len(H)))
    train=s['I']<pieces(n)[0]
    mu,sig,lmean,lstd=readout(H,L,s['idx'],train)
    raw=s['rule'];scale=float(np.sqrt(np.mean(np.sum(raw[train]**2,1))))
    R=memory(v,names,n)
    assert not p.exists()
    p.mkdir()
    features={'H':H,'L':L,'w':w,'B':B,'R':R,'mu':mu,**s};out={}
    for k,val in features.items():
        t=p/(k+'.npy')
        assert np.isfinite(val).all()
        np.save(t,val);out[k]=sha(t)
    a=dict(ids=names,n=n,width=width,m=m,origin=origin,jobs={q:sha(ROOT/'runs'/q/'done.json')for q in origin},
        sig=sig,lmean=lmean,lstd=lstd,scale=scale,files=out,src={q.name:sha(q)for q in files(m,width)})
    print('prepared',m,width,write(p/'ready.json',a),n,H.shape,len(s['idx']),lmean,lstd,scale,sig,round(time.monotonic()-start,2))
def load(m,width):
    p=directory(m,width);a=read(p/'ready.json')
    assert a['src']=={q.name:sha(q)for q in files(m,width)}
    assert a['jobs']=={q:sha(ROOT/'runs'/q/'done.json')for q in a['origin']}
    assert width==a['width'] and a['m']==m
    s={}
    for k,h in a['files'].items():
        f=p/(k+'.npy')
        assert sha(f)==h
        s[k]=np.load(f)
    return SimpleNamespace(**a,**s,total=len(a['ids']),key=sha(p/'ready.json'))
if __name__=='__main__':prepare(sys.argv[1],int(sys.argv[2]))
