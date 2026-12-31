"""Engineering and power diagnostics on previously explored PPE data only."""
from pathlib import Path
import json,os,time,zipfile
import numpy as np
import ppe, crossfit as c, curves
from rank2.panel import build
from rank2.utility import paired
from rank2.replay import bank, METHODS

def panel(task,seed):
    store=c.DATA
    x,meta=ppe.load(store,task)
    ranked,_=curves.inputs(store,task,check_release=False)
    with zipfile.ZipFile(store/'data.zip') as z:
        doc=json.loads(z.read(f'data/{task}_best_of_k/{ppe.FIRST}.json'))
        keys=sorted(map(ppe.tag,doc))
        texts=ppe.standardize(doc,keys)[3]
        bad=np.zeros(len(texts),bool)
        for key,stats in meta['files'].items():
            if stats['errors']:
                bad|=ppe.standardize(json.loads(z.read(f'data/{task}_best_of_k/{key}.json')),keys)[4].any(1)
    rng=np.random.default_rng(seed)
    kept=[];seen=set();conflict=0
    for i in rng.permutation(len(texts)):
        if bad[i]:continue
        q,bodies=texts[i]
        key=' '.join(q.casefold().split())
        if key in seen:continue
        y=x['y'][i]
        if set(np.array(bodies)[y]).intersection(np.array(bodies)[~y]):
            conflict+=1
            continue
        seen.add(key);kept.append(i)
    s=ranked['scores'].transpose(1,2,0)
    panel=build(x['y'][kept],s[kept],[texts[i][1] for i in kept],meta['models'][:13],[task]*len(kept))
    return panel,conflict

def main():
    ppe.ensure(c.DATA)
    start=time.monotonic()
    ans={}
    for h,task in enumerate(c.TASKS):
        x,conflict=panel(task,39219+h)
        # New protocol for development only. One row per independent prompt.
        n=len(x.y)//2
        fit=x.subset(slice(n))
        test=x.subset(slice(n,None)).cached()
        print(task,len(x.y),n,conflict,flush=True)
        u,d=paired(test.y,test.s,8)
        b=bank(fit,8,39300+h,128)
        res=dict(population=x.report(),label_conflicts_dropped=conflict,nselection=n,ndeploy=len(u),
                 y=u.mean(0).tolist(),d=d.mean(0).tolist(),methods={})
        for budget in [48,192,384]:
            z=b.runs(budget,39800+h,4096)[0]
            for i,m in enumerate(METHODS):
                ids=z[:,i,0]
                prob=np.bincount(ids,minlength=len(x.models))/len(ids)
                w=prob@u.mean(0)
                change=prob-np.bincount(z[:,0,0],minlength=len(x.models))/len(ids)
                delta=u@change
                assert np.isclose(delta.mean(),w-u.mean(0)[z[:,0,0]].mean())
                res['methods'].setdefault(budget,{})[m]=dict(prob=prob.tolist(),switch=1-prob@prob,
                    disagreement=prob@d.mean(0)@prob,utility=w,
                    diff=delta.mean(),test_se=delta.std(ddof=1)/np.sqrt(len(u)),
                    cost=z[:,i,1:].mean(0).tolist())
        print(task,'192',[(m,round(o['utility']*100,2),round(o['test_se']*100,2)) for m,o in res['methods'][192].items()])
        print('elapsed',round(time.monotonic()-start,1),flush=True)
        ans[task]=res
        (Path(os.environ['RANK_PRIVATE'])/'dev.json').write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
