"""352. Share the 350 readout cache and add only new unique question-program pairs."""
import draftreader as feature
from reviewcheck import data,evidence,location,HOME,ROOT,sha
import sys,numpy as np
oldsource=feature.source
def additional(m):
    v,x,o=data(m)
    allr,allx=feature.render(v,x,o)
    r,t=original(m)
    assert all(r[u]==lane[:4]for u,lane in allr.items())and t.keys()<=allx.keys()
    new={k:s for k,s in allx.items()if k not in t}
    return {u:[k if k in new else None for k in lane]for u,lane in allr.items()},new
def source(m):
    from reviewlm import sources
    return list(dict.fromkeys(oldsource(m)+sources(m)+[ROOT/'src'/p for p in ('reviewread.py','reviewcheck.py')]))
def fingerprints(m):
    return dict(files=evidence(m),observed=sha(location(m)/'observed.json'),candidates=sha(location(m)/'items.json'))
def parts(m):return {'1':1,'7':2}[m]
def label(m,j,n):return f'read352_{m}_{j}of{n}'
def withreview(fn,m,*args):
    replace=dict(bank=additional,source=source,fingerprints=fingerprints,parts=parts,label=label)
    before={k:getattr(feature,k)for k in replace}
    try:
        for k,v in replace.items():setattr(feature,k,v)
        return fn(m,*args)
    finally:
        for k,v in before.items():setattr(feature,k,v)
original=feature.bank
def load(m):
    r0,h0,l0,b0,w0,q0=feature.load(m)
    r,h,l,b,w,q=withreview(feature.load,m)
    assert np.array_equal(w,w0)
    v,x,o=data(m);row,t=feature.render(v,x,o)
    d={k:i for i,k in enumerate(sorted(original(m)[1]))};d.update({k:i+len(h0)for i,k in enumerate(sorted(additional(m)[1]))})
    assert set(d)==set(t)
    ids={}
    for u,columns in row.items():
        ids[u]=[d.get(k,-1)for k in columns]
        assert ids[u][:4]==r0[u]
        assert all(j==-1 or j+len(h0)==kk for j,kk in zip(r[u],ids[u]))
        assert [int(k>=0)for k in ids[u]]==[int(z[0]=='ok')for z in o[u]['meta']]
    return v,x,o,ids,np.vstack([h0,h]),np.hstack([l0,l]),np.hstack([b0,b]),w,q0+q
if __name__=='__main__':withreview(feature.generate,*sys.argv[1:])
