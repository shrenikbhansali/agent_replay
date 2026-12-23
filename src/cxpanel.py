"""Small paired reports. Cluster resampling always holds all fitted histories together."""
import numpy as np
import cxstats as st

def masks(xs):
    return dict(all=np.ones(len(xs),bool),novel=np.asarray([x["novel_strict"] for x in xs],bool),
                first=np.asarray([x["first"] for x in xs],bool),later=np.asarray([not x["first"] for x in xs],bool),
                multi=np.asarray([len(x["args"])>1 for x in xs],bool))

def batch(cluster,mask,variables,seed=9442026,nboot=10000):
    """Each variable has shape (fits, records). Estimand weights records equally."""
    c=st.Paired(np.asarray(cluster),mask,seed=seed,b=nboot)
    keys=list(variables)
    out={}
    for offset in range(0,len(keys),64):
        names=keys[offset:offset+64]
        y=np.array([variables[k] for k in names],dtype=float)
        assert y.ndim==3 and y.shape[-1]==len(mask) and np.isfinite(y).all()
        y=y[:,:,c.mask]*100
        sums=y.mean(1)@c.group
        dist=sums@c.w.T
        equal=sums/c.group.sum(0)[None,:]
        point=y.mean(2)
        q=np.quantile(dist,[.025,.975],axis=1)
        assert np.allclose((sums.sum(1)/mask.sum()),point.mean(1))
        for i,name in enumerate(names):
            out[name]=dict(mean=st.rounded(point[i].mean()),lo=st.rounded(q[0,i]),hi=st.rounded(q[1,i]),
                           by_fit=st.rounded(point[i]),equal_cluster=st.rounded(equal[i].mean()))
    return dict(info=c.info,levels=out)

def bygroup(groups,variables):
    labels=np.asarray(groups)
    return {str(k):dict(n=int((labels==k).sum()),
              levels={name:st.rounded(100*mat[:,labels==k].mean()) for name,mat in variables.items()})
            for k in np.unique(labels)}

def combine(hists):
    keys=list(hists[0])
    assert all(set(h)==set(keys) for h in hists)
    return {name:np.stack([v[name] for v in hists]) for name in keys}

def contrasts(vals,pairs,counts=True):
    delta={}
    for a,b in pairs:
        name=a+"-"+b
        assert name not in vals and name not in delta and a!=b
        delta[name]=vals[a]-vals[b]
        if counts:
            delta[name+"|won"]=vals[a]*(1-vals[b])
            delta[name+"|lost"]=vals[b]*(1-vals[a])
            assert np.allclose(delta[name],delta[name+"|won"]-delta[name+"|lost"])
    return {**vals,**delta}

def viewstats(y):
    assert y.ndim==2 and y.shape[1]==4 and np.isin(y,[0,1]).all()
    stats={v:y[:,i] for i,v in enumerate("DFRL")}
    stats.update(intersection=y.min(1),union=y.max(1),average=y.mean(1),
                 withdrawal=y[:,3]-y[:,0],interaction=(y[:,0]-y[:,1]-y[:,2]+y[:,3])/2)
    for n in range(5):stats["n"+str(n)]=(y.sum(1)==n).astype(float)
    return stats

def all_panels(xs,vals,filters=None,seed=9442026,subset=None):
    """Dialogue primary intervals. Service bootstrap and service means are diagnostics."""
    if filters is None:filters=masks(xs)
    groups=[x["dialogue"] for x in xs]
    domains=[x["service"] for x in xs]
    assert len(xs)==730 and len(set(groups))==320 and len(set(domains))==10
    compact=vals if subset is None else {k:vals[k] for k in subset}
    out={k:batch(groups,mask,vals if k=="all" else compact,seed) for k,mask in filters.items()}
    out["by_service"]=bygroup(domains,compact)
    out["service_boot"]=batch(domains,filters["all"],compact,seed)
    return out
