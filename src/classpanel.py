"""Turn public answer equivalences into a one-judgment panel for a repeatable task."""
from types import SimpleNamespace as NS
import numpy as np
def reduce_panel(eq,inc=None):
    a,b=np.asarray(eq,int)
    mask=a>=0
    assert np.array_equal(mask,b>=0)
    ids=np.flatnonzero(mask)
    groups={}
    for i in ids:groups.setdefault(int(a[i]),[]).append(int(i))
    assert all(len(set(b[idx]))==1 for idx in groups.values())
    if groups:
        if inc is None:inc=max(groups.values(),key=len)[0]
        assert inc in ids
    else:inc=-1
    # Include the incumbent's order where there is ambiguity. Break remaining ties by slot.
    classes=[];seen=set()
    for i in [inc]+[g[0]for g in groups.values()]:
        if i<0 or int(b[i])in seen:continue
        seen.add(int(b[i]));classes.append(groups[int(a[i])])
    rep=[int(inc)]+[g[0]for g in classes[1:]]if classes else []
    assert len(rep)==len(classes)==len(set(b[ids]))and (inc<0)==(len(rep)==0)
    slot=np.full(len(a),-1,int)
    for j,I in enumerate(classes):slot[I]=j
    valid=slot>=0
    return NS(eq=np.stack([a,b]),inc=inc,k=len(a),m=len(rep),rep=rep,groups=classes,slot=slot,valid=valid,
            discarded=int((mask&~valid).sum()),ambiguous=len(groups)-len(rep),raw_valid=len(ids))
def serve(g,alpha=None):
    if not g.m:return np.empty(0)
    if alpha is None:alpha=1/g.k
    assert 0<=alpha<=1/g.m+1.e-12
    p=np.full(g.m,alpha,float);p[0]=1-(g.m-1)*alpha
    return p
def as_labels(g,labels):
    labels=np.asarray(labels,int)
    assert labels.shape==(g.k,)and np.isin(labels,[0,1]).all()
    assert not np.any(labels[g.eq[0]<0])
    x=labels[g.rep]
    assert x.sum()<=1
    assert all(np.all(labels[I]==x[j])for j,I in enumerate(g.groups))
    return x
