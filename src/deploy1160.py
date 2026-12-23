"""Paired ALFWorld outcomes with and without support, with joint room/fit resampling."""
import sqlite3,sys,json,itertools
import numpy as np
from pathlib import Path
import report1160 as rr
from trace499 import sha,put,ROOT

def compare(model,seeds,arms,meta,traces,keep):
    lookup={(z['seed'],z['arm'],z['support']):j for j,z in meta.items()
            if z['m']==model and z['mode']=='free'}
    ids={}; inputs=[]; keys=None
    for seed in seeds:
        panel={a:[lookup[str(seed),a,v] for v in ('none','cue')] for a in arms}
        flat=list(itertools.chain.from_iterable(panel.values()))
        assert len({meta[j]['labels'] for j in flat})==1
        assert len({meta[j]['device'] for j in flat})==1
        wins=[]
        for a,(u,v) in panel.items():
            assert meta[u]['adapter'] and meta[u]['adapter']==meta[v]['adapter']
            for j in (u,v):
                rows=[z for z in traces[j] if keep is None or z['key'] in keep]
                pairs=[(z['key'],z['room'],z['family']) for z in rows]
                if keys is None:keys=pairs
                assert pairs==keys
                wins.append([int(z['win']) for z in rows])
        ids[seed]=panel
        inputs.append(wins)
    k,n=len(seeds),len(keys)
    x=np.array(inputs).reshape(k,len(arms),2,n)
    rooms=sorted({g[1] for g in keys}); r=len(rooms)
    labels=[rooms.index(g[1]) for g in keys]
    rng=np.random.default_rng(1163)
    sw=rng.multinomial(k,[1/k]*k,10000)/k
    rw=rng.multinomial(r,[1/r]*r,10000)[:,labels]
    rw=rw/rw.sum(axis=1,keepdims=True)
    def summarize(z):
        off,on=z[...,0],z[...,1]
        return np.stack([off,on,(off+on)/2,np.minimum(off,on),on-off],axis=-1)
    means=summarize(x.mean(axis=(0,3)))*100
    reps=summarize(np.einsum('bs,bt,savt->bav',sw,rw,x,optimize=True))*100
    point={a:dict(counts=x[:,i].sum(-1).tolist(),pp=means[i].tolist()) for i,a in enumerate(arms)}
    differences={}
    for i,j in itertools.combinations(range(len(arms)),2):
        delta=means[i]-means[j]
        lo,hi=np.percentile(reps[:,i]-reps[:,j],[2.5,97.5],axis=0)
        differences[arms[i]+'_minus_'+arms[j]]=np.stack([delta,lo,hi],axis=1).round(3).tolist()
    return dict(ids=ids,n=n,rooms=r,arms=point,paired=differences)

def report(tag):
    data=ROOT/'results/program/1160'
    ref=data/(tag+'.json')
    previous=json.loads(ref.read_text())
    meta,traces=rr.collect()
    assert set(meta)==set(previous['runs']) and all(m['check']==previous['runs'][j]['check'] for j,m in meta.items())
    clean=rr.cleankeys()
    out=dict(code=sha(Path(__file__)),source=sha(ref),fields=['unaided','assisted','half','lower','effect_of_assistance'])
    for panel,keep in [('all',None),('excluding_bank_scenarios',clean)]:
        out[panel]={}
        for name,m,seeds,arms in [
            ('olmo3','o37',[115401,115402,115403],['hide','mix','show']),
            ('olmo2','o37',[115401,115402],['hide','mix','show','memory','visible']),
            ('phi','phi14',[115401],['hide','mix','show','memory','visible'])]:
            out[panel][name]=compare(m,seeds,arms,meta,traces,keep)
    put(data/('deployment_'+tag+'.json'),out)
    for name,x in out['all'].items():
        print(name, {k:t['counts'] for k,t in x['arms'].items()})
        for k,t in x['paired'].items():
            if k.startswith('hide'):print(k,t)

if __name__=='__main__':
    assert sys.argv[1].isalnum()
    report(sys.argv[1])
