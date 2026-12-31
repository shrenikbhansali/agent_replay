"""Inspect selection-only scoring pathologies by system. Store only aggregates."""
from pathlib import Path
import os,json
import numpy as np
import unicodedata
from rank2.mt_enroll import path,lines,norm
from rank2.mt_data import samples,SEL,sha
from rank2.mt_eval import Evaluation,group_weights,top
from rank2.mt_lock import verify
from rank2.decision import save

def strings(d,name):
    z=lines(path(f'{d.year}/'+name),count(d))
    return [z[i] for i in d.indices]

def count(d):
    from rank2.mt_enroll import EXTRA
    return EXTRA['panels'][d.key]['rows']

def features(src,hyp):
    assert len(src)==len(hyp)
    def share(a,b):
        if not b:return 0.
        return len(set(a.split())&set(b.split()))/max(len(set(b.split())),1)
    def latin(z):
        return sum('LATIN' in unicodedata.name(x,'') for x in z if x.isalpha())/max(1,sum(x.isalpha() for x in z))
    a=list(map(norm,src));b=list(map(norm,hyp))
    return dict(copy=np.array([s==t for s,t in zip(a,b)]),
                overlap=np.array([share(s,t) for s,t in zip(a,b)]),
                latin=np.array([latin(t) for t in b]),
                length=np.array([len(t)/max(1,len(s)) for s,t in zip(a,b)]),
                short=np.array([len(t)<.2*len(s) for s,t in zip(a,b)]))

def diagnose(d):
    assert d.part=='select'
    src=strings(d,f'sources/{d.lp}.txt')
    w=group_weights(d.groups);y=d.grade();p=top(d.scores)
    pick=np.einsum('i,itj->tj',w,p)
    uniform=w@y
    g=dict()
    for i,s in enumerate(d.systems):
        h=strings(d,f'system-outputs/{d.lp}/{s}.txt')
        ft=features(src,h)
        g[s]=dict(grade=float(uniform[i]),rater_means=[float(w@v[:,i]) for v in d.humans],
            chosen=pick[i].tolist(),raw_mean=(w@d.scores[:,i,:]).tolist(),
            max=float(pick[i].max()),bottom=float(w@(y[:,i]==y.min(1))),
            **{name:float(w@x) for name,x in ft.items()})
    rank=[]
    for j,m in enumerate(d.models):
        pp=p[:,:,j]
        scores=d.scores[:,:,j]
        assert np.isclose(w@pp.sum(1),1)
        rank.append(dict(judge=m,grade=float(w@(pp*y).sum(1)),worst=float(w@(pp*(y==y.min(1,keepdims=True))).sum(1)),
            top_ties=float(w@((pp>0).sum(1)>1)),identical=float(w@(np.ptp(scores,axis=1)==0)),
            lo=float(scores.min()),hi=float(scores.max()),distinct=len(np.unique(scores)),mode=d.systems[int(pick[:,j].argmax())]))
    return dict(systems=g,judges=rank,mean=float(uniform.mean()),n=len(src),models=d.models)

def main():
    z=verify()
    out={}
    for d in samples('select'):
        lock=z['panels'][d.key]
        assert lock['fingerprint']==d.fingerprint()
        out[d.key]=a=diagnose(d)
        assert np.allclose([q['grade'] for q in a['judges']],lock['choices']['Full']['score'],rtol=0,atol=1.e-10)
        print(d.year,d.lp,d.unit,'mean',round(a['mean'],1),[(s,round(v['grade'],1),round(v['max'],2),round(v['copy'],2))
            for s,v in a['systems'].items() if v['max']>.40 or v['copy']>.10],flush=True)
    save(Path(os.environ['RANK_PRIVATE'])/'mt_diagnose.json',dict(job=os.environ['SLURM_JOB_ID'],
        code=sha(Path(__file__)),lock=sha(SEL),panels=out))
if __name__=='__main__':main()
