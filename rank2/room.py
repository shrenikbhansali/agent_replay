"""Available finite gain and optimistic bootstrap reference, at fixed field."""
import numpy as np
import sys, json, os
from pathlib import Path
from rank2.acquire import ROOT,sha
from rank2.decision import save,PRIMARY

def evaluate(path,task):
    b=ROOT/'rank2/evidence/decision'
    x=json.loads((b/f'{task}_main.json').read_text())
    z=json.loads((b/f'{task}_bootstrap.json').read_text())
    pr=json.loads((ROOT/'prereg/rank2_forecasts.json').read_text())['panels'][task]
    assert x['models']==z['models']==pr['models']
    ref=int(np.argmax(pr['utility']))
    with np.load(path) as d:
        y=d['test']
        p=d['prob']
        gain=d['contrasts'][:,0]
    assert p.shape==(len(y),len(z['methods']),len(x['models'])) and len(y)==z['outer']
    assert (p>=0).all() and (p.sum(-1)==1).all()
    np.testing.assert_allclose(np.quantile(gain,z['contrasts']['halveearly-halvepair']['joint']['quantiles']),
                               z['contrasts']['halveearly-halvepair']['joint']['values'],atol=1.e-13,rtol=0)
    def summarize(a):
        return dict(mean=a.mean(),quantiles=np.quantile(a,[.025/3,.025,.5,.975,1-.025/3]).tolist(),
            fraction_above={str(v):float(np.mean(a>=v)) for v in [0,.0025,.005,.01,.02]})
    u=np.array(x['utility'])
    est=x['estimates']['192']['methods']
    out=dict(task=task,seed=z['seed'],draws=z['outer'],reference=ref,oracle=u.max(),pilot_ref=u[ref],
             hash=sha(path),estimators={})
    realized={}
    for i,m in enumerate(z['methods']):
        g=(y*p[:,i]).sum(1)
        realized[m]=g
        oracle=y.max(1)-g
        assert oracle.min()>=-1e-14
        oracle=np.maximum(oracle,0)
        out['estimators'][m]=dict(oracle_point=u.max()-est[m]['utility'],
              ref_point=u[ref]-est[m]['utility'],oracle_draws=summarize(oracle),
              ref_draws=summarize(y[:,ref]-g),utility=summarize(g))
    np.testing.assert_allclose(realized['halveearly']-realized['halvepair'],gain,atol=1.e-13,rtol=0)
    out['bootstrap_best_changes']=float(np.mean(y.max(1)>y[:,ref]+1.e-10))
    return out

if __name__=='__main__':
    tasks=set()
    for name in sys.argv[1:]:
        path=Path(name)
        task=path.stem.removesuffix('_bootstrap')
        assert task in PRIMARY and task not in tasks
        tasks.add(task)
        x=evaluate(path,task)
        save(Path(os.environ['RANK_PRIVATE'])/f'{task}_room.json',x)
        print(task,x['estimators']['halvepair'])
