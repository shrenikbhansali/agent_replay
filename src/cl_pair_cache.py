"""Load experimental features, keeping privileged paths explicit and isolated."""
from cl_pair import *

def materialize(ds,m,s,kind,ctx=None):
    meta={}
    if kind=='mixed':
        log=stream(ds,s,'mixed',B)
        return log,np.eye(3)[[x[1]for x in log]],meta
    assert kind in METHODS
    if ctx is None:ctx=context(ds,m,s,kind=='triple')
    h,components,_,_=ctx
    assert len(components)==N*(3 if kind=='triple'else 1)
    given=None
    if kind in ('oracle','truekey'):
        oracle=ROOT/'results'/'cl'/('pair_'+m)/f'oracle_{ds}_{s}.npz'
        with np.load(oracle)as f:
            y=f['y'];given=f['keys'].tolist();sig=str(f['pair'])
        assert sig==fp(rows_for(ctx,ds,s,'pair'))
        meta['oracle']=sha(oracle)
    extra=rows_for(ctx,ds,s,kind,given)
    meta.update(added=fp(extra),observed=fp(h))
    if kind in ('soft','anchor'):
        p,=ROOT.glob(f'runs/pairteach_{ds}_{m}_{s}_*/complete.json')
        info=load(p)
        assert info['rows']==fp(extra)and info['base']==fp(h)
        assert all(sha(p.parent/(k+'.npz'))==v for k,v in info['hashes'].items())
        with np.load(p.parent/'target.npz')as f:goal=f[kind]
        meta.update(distill=sha(p),helper=p.parent.name)
    elif kind=='oracle':goal=np.eye(3)[y]
    else:goal=np.eye(3)[[x['y'if kind=='default'else'goal']for x in extra]]
    rows,labs=trained(ds,s,h,extra,goal)
    return rows,labs,meta

