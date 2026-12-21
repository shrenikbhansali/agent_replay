"""Pinned profiles and direct paired comparisons. Never pool individual prompts as independent seeds."""
from cl_delta import *
from cl_address import find,load
from collections import defaultdict
import csv,sys

DEST=ROOT/'results/cl'
RUNS=[('warm',0)]+[(plan,j)for plan in ('empty','other','mixed')for j in (0,2)]
def save(path,rows):
    assert rows
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('w')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def grouped(rows,cols,keys,spread=False):
    groups=defaultdict(list)
    for r in rows:groups[tuple(r[k]for k in cols)].append(r)
    for fields,values in sorted(groups.items()):
        d=dict(zip(cols,fields));d.update(n_runs=len(values))
        for k in keys:
            z=np.array([v[k]for v in values])
            d[k]=float(z.mean())
            if spread:d[k+'_min']=float(z.min());d[k+'_max']=float(z.max())
        yield d
def endpoint(path,c,step=N):
    d=load(path/'complete.json')
    f=path/f'probe_{step}_{c}.npz'
    a=d['eval'][str(step)][c]
    assert sha(f)==a['sha']
    with np.load(f,allow_pickle=False)as z:
        x=z['logits'];y=z['gold'];ids=z['ids']
    assert len(set(ids))==len(y)==1024
    assert metrics(x,y)==a['score']
    return x,y,ids

def report(model='olmo1',seeds=SEEDS,sets=DSETS):
    runs={};out=[];costs=[];pairs=[];keys=None;arms={}
    directory=DEST/('delta_'+model)
    for ds in sets:
        for seed in seeds:
            base=find(ds,model,seed)
            s=load(base/'complete.json')
            for arm,rep in RUNS:
                path=find(ds,model,seed,arm,rep)
                d=load(path/'complete.json')
                assert d['test']==s['test'] and d['policy']==s['policy'] and d['counts']['steps']==N
                if arm!='warm':
                    assert d['parent']==base.name and d['parent_hash']==sha(base/'complete.json')
                assert sha(path/'adapter/adapter_model.safetensors')==d['adapter']
                n=arm+str(rep);args=dict(ds=ds,model=model,seed=seed,arm=n)
                costs.append(dict(**args,path=path.name,parent=d.get('parent',''),reloaded=d.get('reloaded_max',0),
                    stage_examples=d['train']['rows'],train_s=d['train_s'],total_s=d['total_s'],peak_mib=d['peak_mib'],
                    device=d['device'],adapter_size=d['adapter_bytes'],**d['counts']))
                for i in d['eval']:
                    for c in COHORTS:
                        x,y,ids=endpoint(path,c,int(i))
                        ind=indicators(x,y)
                        if keys is None:keys=list(ind)
                        assert list(ind)==keys
                        out.append(dict(**args,cohort=c,step=int(i),**{k:float(v.mean())for k,v in ind.items()}))
                        if int(i)==N:
                            key=(ds,seed,c)
                            if key in runs:assert np.array_equal(y,runs[key][0])and np.array_equal(ids,runs[key][1])
                            else:runs[key]=y,ids
                            arms[(ds,seed,c,n)]=ind
            for j,k in [('other0','empty0'),('other2','empty2'),('other2','warm0'),('other0','warm0'),('other2','other0'),
                        ('empty2','empty0'),('mixed2','other2'),('mixed2','empty2'),('mixed0','other0'),('mixed2','warm0')]:
                for c in COHORTS:
                    a,b=[arms[ds,seed,c,n]for n in (j,k)]
                    d=dict(ds=ds,seed=seed,model=model,cohort=c,comparison=j+'-'+k)
                    for m in keys:
                        d[m]=float(a[m].mean()-b[m].mean())
                        d[m+'_win']=int((a[m]&~b[m]).sum())
                        d[m+'_loss']=int((~a[m]&b[m]).sum())
                        assert d[m]*1024==d[m+'_win']-d[m+'_loss']
                    pairs.append(d)
    save(directory/'checkpoints.csv',out);save(directory/'costs.csv',costs);save(directory/'paired.csv',pairs)
    ends=[d for d in out if d['step']==N]
    summary=list(grouped(ends,['ds','model','cohort','arm'],keys))
    save(directory/'means.csv',summary)
    paired=list(grouped(pairs,['ds','model','cohort','comparison'],keys,True))
    save(directory/'differences.csv',paired)
    final={(r['ds'],r['cohort'],r['arm']):r for r in summary}
    for ds in sets:
        print('dataset',ds,'ordinary edited F R all5 (old, new)')
        for arm,rep in RUNS:
            n=arm+str(rep)
            print(n, *(' '.join('%5.1f'%(final[ds,c,n][m]*100)for m in ('ordinary','edited','F','R','all5'))for c in COHORTS))
    print('n',len(ends),'paired',len(pairs),'max reload',max(v['reloaded']for v in costs))
if __name__=='__main__':report(*sys.argv[1:])

