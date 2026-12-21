"""313 | Target the performance of the new agent after the rules and memory have adapted."""
import numpy as np,math,time
from rewrite_jac import (response,contrast,weight,fit_pair,Spec,independent,SimpleNamespace)
from graph_tasks import hashid
from joint_agent import Meta,MODES,similarity
from fresh_fit import transform
from agent_signals import represent
def halves(plans,seed):
    ids=sorted(plans,key=lambda u:hashid('agent313|'+str(seed)+'|'+u))
    return [{u:plans[u]for u in ids[i::2]}for i in range(2)]
def selection(whole,side):
    m={e:i for i,e in enumerate(whole.coords)}
    ix={e:i for i,e in enumerate(whole.f.p.pairs)}
    a=np.array([m[e]for e in side.coords],int)
    b=np.array([ix[e]for e in side.f.p.pairs],int)
    assert len(np.unique(a))==len(a)and len(np.unique(b))==len(b)
    assert np.array_equal(whole.A[b],side.A)
    return a,b
def dataset(meta,seed):
    sides=[Meta(meta.bs,meta.book,p)for p in halves(meta.plans,seed)]
    indices=[{k:selection(meta.channels[k],s.channels[k])for k in MODES}for s in sides]
    for k in MODES:
        f=meta.channels[k].f
        for j,n in enumerate((f.sz,len(f.pos))):
            assert np.array_equal(np.sort(np.r_[indices[0][k][j],indices[1][k][j]]),np.arange(n))
    cross=[]
    for i in range(2):
        src,dst=sides[i],sides[1-i]
        a,b=represent([meta.bs[u].q for u in src.plans],[meta.bs[u].q for u in dst.plans])
        cross.append((b@a.T).toarray())
    return sides,indices,cross
def folded(meta,views,p,t,alpha=1.,margin=None,loss='square',compute=True,details=False):
    sides,idx,cross=views
    out={k:SimpleNamespace(direct=np.zeros(len(v.f.pos)),correct=np.zeros(len(v.f.pos)),notes=[],top=[])for k,v in meta.channels.items()}
    for i in (0,1):
        for k in MODES:
            rec=out[k]
            src=sides[i].channels[k];dst=sides[1-i].channels[k]
            f=src.f;q=dst.f
            isrc,jsrc=idx[i][k]
            itgt,jtgt=idx[1-i][k]
            x=t[k][isrc];y=t[k][itgt]
            try:s=fit_pair(f,src.A,x,p,alpha,limit=1800)
            except AssertionError:s=fit_pair(f,src.A,x,p,alpha,limit=4000,tol=2.e-14)
            # Even when the update masks the correction, carry out the same solve as a diagnostic.
            z=response(f,src.A,x,s,q,dst.A,y,cross[i],margin=margin,loss=loss)
            rec.direct[jtgt]=z.direct
            rec.correct[jsrc]=z.weight if compute else 0.
            info=z.info.copy();info.pop('seconds')
            info.update(side=i,mode=k,source_diff=s.stats['crit'],gap=s.stats['rel'],fit_steps=s.stats['steps'])
            rec.notes.append(info)
            if details:rec.top.append((src,dst,isrc,itgt,x,y,z,cross[i]))
    return out
def score(proposal,p,k):
    v=proposal[k]
    if p=='signed':return v.direct+v.correct
    if p=='direct':return v.direct
    if p=='clipped':return np.maximum(v.direct+v.correct,0.)
    if p=='magnitude':return abs(v.direct+v.correct)
    raise KeyError(p)
def measure(direct,corr):
    eps=1.e-10
    s=direct+corr
    mag=float(abs(s).sum());n=float(abs(corr).sum())
    norm=(np.linalg.norm(direct)*np.linalg.norm(s))
    return dict(direct=float(direct.sum()),response=n,signed=float(s.sum()),mass=mag,
        active=int((abs(s)>eps).sum()),prior=int((abs(direct)>eps).sum()),neg=int((s< -eps).sum()),
        reversal=float(np.maximum(-s,0.).sum()/max(mag,eps)),
        opposes=float(np.maximum(-corr,0.).sum()/max(n,eps)),
        cosine=float((direct@s)/max(norm,eps)))
def diagnostic(m,a,pol):
    from response_history import history,get_name,terms,AREACODES,boards,rulebook,scores,fit,save,OUT
    h=history(get_name(m,a,pol));p=terms(h.args)
    stream=boards(AREACODES[a],'stream')
    z0=scores('olmo'+m,AREACODES[a])
    book={u:rulebook(stream[u],AREACODES[a])for u in h.archive}
    meta=Meta(stream,book,h.archive)
    alpha=1.
    old={c:float(z0['stream',c[0]][c[1]])for v in meta.channels.values()for c in v.coords}
    new=h.post[-1]
    _,cal,_,raw=fit(meta,old,p,alpha)
    t={k:r['t']for k,r in raw.items()};tnew={}
    for i,k in enumerate(MODES):
        v=meta.channels[k]
        tnew[k]=transform(np.array([new[c]for c in v.coords]),cal[i])
    tic=time.monotonic()
    v=dataset(meta,313)
    taught=folded(meta,v,p,t,alpha,details=True)
    rec=[]
    for k in MODES:
        d=taught[k]
        print('gradient',m,a,pol,k,measure(d.direct,d.correct),d.notes,round(time.monotonic()-tic,1),flush=True)
        for i,(src,dst,ix,iy,x,y,g,V)in enumerate(d.top):
            dx=tnew[k][ix]-x;dy=tnew[k][iy]-y
            direct=p.floor*contrast(dst.f,dy);old=p.floor*contrast(src.f,dx)
            a0,b0,update,it,rel=g.linear.jvp(old,tol=1.e-7)
            change=g.read.mv(update)
            assert abs(change@g.direct-g.weight@old)<.001*max(1.,abs(change@g.direct))
            active=set(np.flatnonzero(g.linear.cols))
            for eps in [.005,.05,.2,1.]:
                x1=x+dx*eps;y1=y+dy*eps
                s=fit_pair(src.f,src.A,x1,p,alpha,limit=2500,tol=2.e-14)
                r=response(src.f,src.A,x1,s,dst.f,dst.A,y1,V,tol=1.e-6)
                predicted=g.gap+eps*(direct+change)
                fixed=g.gap+eps*direct
                actual=r.gap
                verb=float(np.sqrt(np.mean((predicted-actual)**2)))
                base=float(np.sqrt(np.mean((fixed-actual)**2)))
                diff=float(g.loss-r.loss)
                change0=float(eps*(g.direct@direct))
                change1=float(eps*(g.direct@(direct+change)))
                xcol=set(np.flatnonzero(r.linear.cols))
                rec.append(dict(size=m,domain=a,policy=pol,mode=k,fold=i,step=eps,
                         old_loss=g.loss,new_loss=r.loss,gain=diff,direct=change0,aware=change1,
                         rmse=verb,constant=base,ratio=verb/base if base>0 else 0.,target_n=len(predicted),current_free=len(active),
                         switch=len(xcol^active),tolerance=rel,forward_iters=it,**{k:v for k,v in g.info.items()if k not in ('direct',)}))
                print('prediction',m,a,pol,k,i,eps,*[round(z,5)for z in (base,verb,diff,change0,change1)],len(xcol^active),round(time.monotonic()-tic,2),flush=True)
    save(OUT/f'jac313_{m}_{a}_{pol}.csv',rec)
    print('verified',m,a,pol,len(rec),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':
    import sys
    m,a=sys.argv[1:3]
    for pol in sys.argv[3:]:diagnostic(m,a,pol)
