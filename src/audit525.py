"""Conditional paired analysis after receipt verification, clustered by normalized query."""
from verify525 import *
import numpy as np
def data(folder,m):
    rec=load(folder/'graded.json')
    assert rec['model']==m and rec['grader']==sha(ROOT/'src/verify525.py')
    assert all(sha(folder/f)==v for f,v in rec['files'].items())
    d=origin(m,rec['part'],rec['origin'])
    assert sha(d/'complete.json')==rec['receipt'] and sha(d/'paths.jsonl')==load(d/'complete.json')['path']
    return list(csv.DictReader((folder/'episodes.csv').open()))
def draws(y,seed=10525,n=10000):
    label=sorted(set(y));where=[label.index(k)for k in y]
    counts=np.random.default_rng(seed).multinomial(len(label),np.ones(len(label))/len(label),size=n)
    a=counts[:,where].astype(float)
    return a/a.sum(axis=1)[:,None]
def summarize(k,a,m,vs,weights):
    d=sum(s*vs[v][k]for v,s in a)
    x=weights@d
    lo,hi=np.percentile(x,[2.5,97.5])
    return dict(model=m,metric=k,contrast=''.join([('+'if s>0 else '-')+v for v,s in a]).lstrip('+'),
      n=len(d),estimate=float(np.mean(d)),low=float(lo),high=float(hi),positive=int(sum(d>1e-8)),negative=int(sum(d< -1e-8)))
def diff(a,b):return [(a,1),(b,-1)]
def run():
    target=goals()
    file=base.PUBLIC.parent/'train_goals.json'
    assert load(base.SPLIT)['sources'][str(file.relative_to(ROOT))]==sha(file)
    meta=load(file)
    clusters=[norm(meta[k]['query'])for k in target];assert len(set(clusters))==148
    keys=list(map(hx,target));weights=draws(clusters)
    tab=[];checks=[];sources={}
    for m in ['olmo7','zd']:
        modes=list(SCRIPTS)+list(ACTORS)
        parts=[('fixed','scripts'),(m,'model'),(m,'options')]
        rows=[]
        for name,v in parts:
            source=OUT/name/v
            sources[str(source.relative_to(ROOT))]=sha(source/'graded.json')
            rows.extend(data(source,name))
        blocks={key:[r for r in rows if r['mode']==key]for key in modes}
        fields=['reward','exact','near','steps','tokens','calls']
        for b in blocks.values():assert [r['case']for r in b]==keys
        vs={v:{k:np.array([float(x[k])for x in b])for k in fields}for v,b in blocks.items()}
        assert len(set(tuple(x['head']for x in b)for b in blocks.values()))==1
        for a,b in [('ML','MM'),('LL','LM'),('AL','AM')]:
            count=sum(u['choice']!=v['choice']for u,v in zip(blocks[a],blocks[b]))
            checks.append(dict(m=m,a=a,b=b,changed=count))
            assert count==0
        comparisons=[diff(a,b)for a,b in [('MM','LM'),('ML','LL'),('MM','ML'),('LM','LL'),('AM','AL'),
                     ('MM','LL'),('LL','AL'),('XL','LL'),('ML','AL'),('LM','AM'),('MM','AM')]]
        comparisons.insert(0,[('MM',1),('LM',-1),('ML',-1),('LL',1)])
        for a in comparisons:
            for f in fields:tab.append(summarize(f,a,m,vs,weights))
        for mode in modes:
            for f in ('reward','exact'):tab.append(summarize(f,[(mode,1)],m,vs,weights))
    dest=OUT/'paired';dest.mkdir(exist_ok=False)
    print('done',put(dest/'receipt.json',dict(contrasts=write(dest/'contrasts.csv',tab),
        grader=sha(Path(__file__)),checks=checks,files=sources,clusters=len(set(clusters)),
        groups=hx(clusters),job=os.environ['SLURM_JOB_ID'])))
    for t in tab:
        if t['metric']=='reward':print(t['model'],t['contrast'],*[round(t[k],4)for k in ('estimate','low','high')])
if __name__=='__main__':
    os.umask(0o077);run()

