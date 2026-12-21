"""Reconstruct the assistance by rehearsal contrast and find its sensitivity to a changed deployment menu."""
import sqlite3,os,sys,csv,collections,itertools
import experience744 as d
from experience744 import ROOT,Path,hx,sha,put,load,write,np
OUT=ROOT/'results/program/832'
METRICS=('joint','method','valid','arguments','declared','copies')
def boot(labels):
    assert len(labels)==18
    rng=np.random.default_rng(11729)
    weights=np.zeros((10000,len(labels)))
    for j in range(3):
        ids=[i for i,v in enumerate(labels)if v[0]==j]
        assert len(ids)==6
        weights[:,ids]=rng.multinomial(6,[1/6]*6,10000)/18
    return weights
def estimate(m):
    root=d.OUT/m/'3';proof=load(root/'checked.json')
    def read(k):
        p=root/(k+'.csv')
        assert sha(p)==proof['files'][k]
        with p.open()as f:yield from csv.DictReader(f)
    groups={};sources={};checks={}
    for setup in ('bare','menu'):
        checks[setup]={(z['contrast'],z['metric']):z for z in read(setup+'_contrasts')if z['rep']=='mean' and z['panel']=='all'}
        for r in read(setup+'_cases'):
            pair=int(r['pair'])
            if pair<0:continue
            key=(int(r['at']),pair,r['api'],r['key'])
            rep=r['policy'][-1];sign=int(r['assignment'])
            assert sign in (-1,1)
            assert sources.setdefault((key,rep,sign),r['policy'])==r['policy']
            label=setup,rep,sign,r['view']
            assert label not in groups.setdefault(key,{})
            groups[key][label]=np.array([float(r[h])for h in METRICS])
    assert len(groups)==576
    keys=sorted(groups);labels=sorted(set(k[:2]for k in keys))
    assert all(len(v)==24 for v in groups.values())
    raw=np.array([[[[[groups[k][s,v,b,h] for h in ('full','blank')]for b in (1,-1)]for v in '123']for s in ('bare','menu')]for k in keys])
    raw=raw.reshape(len(labels),32,2,3,2,2,len(METRICS))
    assert all(len({k[:2]for k in keys[i*32:(i+1)*32]})==1 for i in range(len(labels)))
    pairs=raw.mean(axis=1);avg=pairs.mean(axis=2)
    matrix=boot(labels)
    rows=[]
    def score(context,rep,contrast,p,verify=False):
        x=p.mean(axis=0)
        lo,hi=np.quantile(matrix@p,[.025,.975],axis=0)
        for i,metric in enumerate(METRICS):
            if verify:
                z=checks[context][contrast,metric]
                assert np.allclose([x[i],lo[i],hi[i]],[float(z[k]) for k in ('estimate','lo','hi')],atol=1.e-11,rtol=1.e-11)
            rows.append(dict(model=m,setup=context,rep=rep,contrast=contrast,metric=metric,
                value=x[i],lo=lo[i],hi=hi[i],positive=int(np.sum(p[:,i]>1e-10))))
    for rep in ('mean','1','2','3'):
        values=avg if rep=='mean'else pairs[:,:,int(rep)-1]
        for i,context in enumerate(('bare','menu','bare-menu')):
            a=values[:,i]if i<2 else values[:,0]-values[:,1]
            on=a[:,0,0]-a[:,1,0];off=a[:,1,1]-a[:,0,1]
            aligned=(a[:,0,0]+a[:,1,1])/2
            opposite=(a[:,1,0]+a[:,0,1])/2
            for label,p in [('D',(on+off)/2),('full_effect',on),('blank_effect',off),('match',aligned),('mismatch',opposite)]:
                score(context,rep,label,p,i<2 and rep=='mean')
            score(context,rep,'assistance_exposed',a[:,0,0]-a[:,0,1])
            score(context,rep,'assistance_unexposed',a[:,1,0]-a[:,1,1])
    return rows,sha(root/'checked.json')
def run(m):
    rows,proof=estimate(m)
    folder=OUT/m;folder.mkdir(parents=True,exist_ok=False)
    print('verified',put(folder/'checked.json',dict(model=m,source=proof,job=os.environ['SLURM_JOB_ID'],
        code=sha(Path(__file__)),data=write(folder/'effects.csv',rows))))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)
