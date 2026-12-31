"""Numeric development restricted to WMT23. Check the archive implementation independently."""
import os,sys,json
from pathlib import Path
import numpy as np
from rank2.mt_data import samples,ENROLL,PLAN,sha,ROOT
from rank2.mt_stage import DATA,CODE
from rank2.mt_eval import Evaluation,group_weights,choose
from rank2.decision import save

def reference():
    p=DATA/'mt_metrics_eval/tau_optimization.py'
    assert sha(p)=='40af0d46f43f6b67745ebaf716998602514ca9ccfb48aa46c29906d73498eda9'
    sys.path.insert(0,str(DATA))
    from mt_metrics_eval import tau_optimization as tau
    assert Path(tau.__file__).resolve()==p.resolve()
    return tau

def compare(tau,d,e):
    rows={}
    w=np.full(len(d.indices),1/len(d.indices))
    for j,m in enumerate(d.models):
        v=tau.tau_optimization(d.scores[:,:,j],e.y,tau.TauSufficientStats.acc_23,1.)
        ours,thr=e.cal[j].optimize(w[None])
        their_check=e.cal[j].fixed(w,v.best_threshold)
        assert abs(v.best_tau-ours[0])<1e-9 and abs(their_check-ours[0])<1e-10
        assert abs(e.cal[j].fixed(w,thr[0])-ours[0])<1e-10
        rows[m]=dict(acc=ours[0],upstream=v.best_tau,threshold=thr[0],upstream_threshold=v.best_threshold)
    return rows

def run():
    tau=reference()
    out=dict(stage='dev',job=os.environ['SLURM_JOB_ID'],enroll=sha(ENROLL),plan=sha(PLAN),
        upstream=CODE,code={k:sha(ROOT/'rank2'/k) for k in ['mt_dev.py','mt_eval.py','mt_data.py']},panels={})
    for d in samples('dev'):
        assert d.year=='wmt23'
        n,t,j=d.scores.shape
        y=d.grade()
        e=Evaluation(d.scores,y);w=group_weights(d.groups)
        r=compare(tau,d,e)
        z,ep=e.fit(w[None])
        chosen={k:d.models[choose(v)[0]] for k,v in z.items()}
        val={k:float(z['Full'][0,d.models.index(m)]) for k,m in chosen.items()}
        rec=dict(panel=d.fingerprint(),n=n,t=t,models=d.models,unit=d.unit,cells=n*t*j,
            human_labels=n*t,needed=int(e.query.sum()),union=int((e.top>0).any(2).sum()),
            reference=r,metrics={k:v[0].tolist() for k,v in z.items()},chosen=chosen,value=val)
        out['panels'][d.key]=rec
        print(d.key,n,t,j,rec['needed'],n*t,
            max(abs(a['acc']-a['upstream']) for a in r.values()),flush=True)
        print([(k,chosen[k],round(val[k],4)) for k in ('Pair','Two','Eight','RRP','Full')])
    assert len(out['panels'])==3
    save(Path(os.environ['RANK_PRIVATE'])/'mt_dev.json',out)
if __name__=='__main__':run()
