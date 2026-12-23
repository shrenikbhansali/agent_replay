"""Finite-sample bounds for controllers that leave entirely legal histories unchanged."""
from collections import defaultdict
import sys,json,hashlib
from pathlib import Path
import numpy as np
from intervals1168 import Paired
from bxproof import ROOT,load,sha,freeze
OUT=ROOT/'results/program/1211'
DISPLAY=['cue','none']
VIEWS=['none','cue']
EFFECTS={
    'visible':[(1,'cue','cue'),(-1,'none','cue')],
    'hidden':[(1,'cue','none'),(-1,'none','none')],
    'actual':[(1,'cue','cue'),(-1,'none','none')],
    'help_hide':[(1,'cue','none'),(-1,'cue','cue')],
    'solo_hide':[(1,'none','none'),(-1,'none','cue')],
}
EFFECTS['difference']=EFFECTS['hidden']+[(-s,v,m)for s,v,m in EFFECTS['visible']]
def envelope(y,e):
    assert np.isin(y,[0,1]).all()and e.dtype==bool and e.shape==y.shape
    return np.stack([y*(~e),y,y*(~e)+e],axis=-1)
def contrast(rows,terms,view):
    assert len(set((v,m)for s,v,m in terms))==len(terms)
    return sum(s*rows[v,m][:,view,::s]for s,v,m in terms)
def test():
    from itertools import product
    rng=np.random.default_rng(18)
    for _ in range(50):
        rows={(v,m):envelope(rng.integers(2,size=(1,2)),rng.random((1,2))<.5)for v in VIEWS for m in DISPLAY}
        for terms in EFFECTS.values():
            for view in (0,1):
                b=contrast(rows,terms,view)[0]
                values=[sum(s*rows[v,m][0,view,i]for (s,v,m),i in zip(terms,z,strict=True))
                        for z in product((0,2),repeat=len(terms))]
                assert min(values)==b[0]<=b[1]<=b[2]==max(values)
    print('All extremal contrasts agree with direct enumeration.')
def analyze(src,name):
    d=load(src);grid=defaultdict(lambda:defaultdict(dict));cells={};effects={}
    assert src.parent.name=='1198'
    for job,x in d['runs'].items():
        env,m,k,donor,arm,log,subset,mode=x['args']
        if mode not in DISPLAY:continue
        n=d['columns'][env]
        score=np.asarray(x['outcomes'])
        assert len(score)==len(d['units'][env])and int(k)==x['seed']and x['job']==job
        bounds=envelope(score[:,:,n.index('success')],score[:,:,n.index('illegal')]>0)
        group=grid[env,m,donor,arm,subset][int(k)]
        assert (log,mode)not in group
        group[log,mode]=bounds
    for key,g in grid.items():
        env=key[0];idx=sorted(k for k in g if len(g[k])==4)
        if not idx:continue
        ci=Paired(d['units'][env],len(idx),1211)
        def summarize(z):
            assert (z[:,:,0]<=z[:,:,1]).all()and (z[:,:,1]<=z[:,:,2]).all()
            return {k:ci.effect(z[:,:,j])for j,k in enumerate(['lower','observed','upper'])}
        for i,view in enumerate(VIEWS):
            for v,m in sorted(g[idx[0]]):
                label='/'.join((*key,v,m,view))
                vec=np.stack([g[k][v,m][:,i]for k in idx])
                cells[label]=dict(seeds=idx,estimates=summarize(vec),
                    impacted=(vec[:,:,2]-vec[:,:,0]).sum(1).astype(int).tolist())
            for effect,terms in EFFECTS.items():
                out=summarize(np.stack([contrast(g[k],terms,i)for k in idx]))
                title='/'.join((*key,effect,view))
                effects[title]=dict(seeds=idx,estimates=out)
                if effect in ('visible','difference'):
                    print(title,[round(out[k]['mean'],2)for k in ('lower','observed','upper')],flush=True)
    assert effects
    files=[src,Path(__file__).resolve(),ROOT/'src/intervals1168.py']
    freeze(OUT/(name+'.json'),dict(cells=cells,effects=effects,terms=EFFECTS,views=VIEWS,
           sources={str(p.relative_to(ROOT)):sha(p)for p in files}))
if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        analyze(ROOT/'results/program/1198'/(sys.argv[1]+'.json'),sys.argv[2])
