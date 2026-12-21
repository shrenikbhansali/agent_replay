"""Reconstruct learned output rows, rule scores, episodic values and decision logic independently on CPU."""
from fit428 import ROOT,HERE,REPS,RATES,ARMS,MASKS,pub,label,approved,menu_path,get,read,write,sha,NS,np,torch
from fit428 import name,args,sources,tags,visible,variants
from structmodel import public,propose,positions
from structcheck import recover,probability
from board428 import pair,chain
import sys,itertools,time,gc,os
def checkpath(m,a,r,q):return HERE/'checks'/(label(m,a,r,q)+'.json')
def marks(a):
    return tags(a)|{p.name:sha(p)for p in sources()+[ROOT/'src'/'check428.py',ROOT/'src'/'structcheck.py']}
def loc(m,a,r,q):
    [d]=(ROOT/'runs').glob(name(m,a,r,q)+'_*/complete.json')
    return d.parent
def confirm(m,a,r,q):
    f=checkpath(m,a,r,q)
    c=read(f);d=loc(m,a,r,q)
    assert c['key']==sha(d/'complete.json')and c['files']==marks(a)
    assert c['release']==sha(pub(m,a,r,q))and c['menu']==sha(menu_path(m,a))
    return d,read(d/'complete.json'),c
def scorecard(b,menu):
    # Use raw local positions, independently gather and pad the two alternatives.
    mapping=np.full((b.total,2,8),-1,int)
    bonus=np.zeros((b.total,2));meta=np.zeros((b.total,3))
    for i,(u,both)in enumerate(menu.items()):
        assert u==b.u.names[i]
        compare_nodes=both['A'][0]!=both['B'][0]
        for j,k in enumerate('AB'):
            nodes,links=both[k]
            edges=[(s,s)for s in nodes]if compare_nodes else links
            ix=[b.u.grid[i][p,q]for p,q in edges];assert min(ix)>=0
            mapping[i,j,:len(ix)]=ix
            bonus[i,j]=float(not compare_nodes and len(set(x for x,y in links))==len(links)and len(set(y for x,y in links))==len(links))
        meta[i]=[1.,(len(nodes)-4)/2.,both['offset']]
    def evaluate(x,h):
        p=np.logaddexp(0.,meta@np.r_[h,1.])
        z=np.r_[x,0.][mapping].sum(2)+bonus*p[:,None]
        return z[:,1]-z[:,0]
    return evaluate
def replay(b,z,r,q,fn):
    m,a=b.m,b.a;f=loc(m,a,r,q)
    doc=read(f/'complete.json')
    cfg=args(m,a,r,q)
    assert read(f/'args.json')==vars(cfg)and f.name.endswith('_'+doc['job'])
    assert doc['cert']==b.cert and doc['n']==b.n and doc['total']==b.total
    assert all(abs(b.cfg[k]-doc['cfg'][k])<1.e-6 for k in b.cfg)
    assert sha(pub(m,a,r,q))==doc['input']and doc['menu']==sha(menu_path(m,a))
    h=read(f/'hashes.json')
    assert h=={p.name:sha(p)for p in sources()}and all(sha(f/'code'/k)==v for k,v in h.items())
    p,y=visible(m,a,r,q,z)
    assert int(y.sum())==doc['wins'] and list(doc['models'])==list(ARMS)
    P=positions(b.u,0,b.n,p,'cpu');maxgap=0.;count=0
    for arm in ARMS:
        rec=doc['models'][arm];scale=variants()[arm][1]
        assert tuple(rec['components'])==scale
        file=f/(arm+'.npz');path=f/(arm+'.json')
        assert sha(file)==rec['state']and sha(path)==rec['actions']
        with np.load(file,allow_pickle=False)as t:theta=dict(t.items())
        out=read(path);trace=theta.pop('trace')
        assert rec['iters']==len(trace)and len(trace)<=155 and trace[-1,0]<=trace[0,0]+1.e-6
        assert np.isfinite(trace).all() and rec['loss']==trace[-1,0]and rec['grad']==trace[-1,1]
        n=b.n;x,e,c,reg=recover(b,theta,n,scale)
        loss=-probability(P,x+e,c)@y
        gap=max(abs(np.array([loss+reg,loss,0.,reg])-trace[-1,[0,2,3,4]]))
        assert gap<1.e-5,(arm,gap)
        maxgap=max(maxgap,gap)
        assert out['free']==propose(b.u,x+e,c,n,b.total)
        if arm=='hit':
            w=b.H.astype(np.float64)@(theta['w'][1]-theta['w'][0])
            g=x-b.initial-w
            assert list(out['options'])==list(MASKS)
            assert not any(out['options']['000'])
            for key,yhat in out['options'].items():
                i,j,k=map(int,key)
                raw=fn(b.initial+i*w+j*g+k*e,c if j else b.primary)
                assert np.array_equal(raw>1.e-7,yhat)
                count+=len(yhat)
        else:
            assert list(out['options'])==['111']
            assert np.array_equal(fn(x+e,c)>1.e-7,out['options']['111'])
            count+=len(out['options']['111'])
    path=checkpath(m,a,r,q)
    stamp=dict(files=marks(a),key=sha(f/'complete.json'),menu=doc['menu'],release=doc['input'],maxerror=float(maxgap),count=count)
    if path.exists():assert read(path)['key']==stamp['key']and read(path)['files']==stamp['files']
    else:write(path,stamp)
    print('verified',m,a,r,q,count,maxgap,flush=True)
def run(m,a,start,end):
    torch.set_num_threads(3)
    t=time.monotonic()
    b=public(m,a);z=get(m,a)
    p=propose(b.u,b.initial,b.primary,0,b.total)
    assert p=={k:v['A']for k,v in z['menu'].items()}
    for i,u in enumerate(b.u.names):
        item=pair(b.u,i,b.initial,b.primary,p[u]);old=z['menu'][u]
        assert all(item[k]==old[k]for k in ('A','B','kind'))and abs(item['gap']-old['gap'])<1.e-7
        assert abs(item['offset']-old['offset'])<1.e-7
    fn=scorecard(b,z['menu'])
    assert max(fn(b.initial,b.primary))<1.e-7
    print('replayed menus',m,a,float(time.monotonic()-t),flush=True)
    for r in range(int(start),int(end)):
        for q in RATES:replay(b,z,r,q,fn)
        gc.collect()
        print('completed',r,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])

