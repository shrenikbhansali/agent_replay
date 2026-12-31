"""One-system changes in WMT25 ESA. Freeze all exclusion-specific decisions."""
from pathlib import Path
import os,json
import numpy as np
from rank2.mt_data import samples,SEL,sha,ROOT
from rank2.mt_eval import Evaluation,group_weights,choose
from rank2.mt_lock import verify
from rank2.decision import save
ADMIT=ROOT/'prereg/rank2_mt_admission.md'
IDS=ROOT/'prereg/rank2_mt_admission_ids.json'
RULES=['Pair','Two','Eight','RRP','Full']

def models(d,w):
    assert d.part=='select'
    out={}
    for omit in range(d.scores.shape[1]):
        e=Evaluation(np.delete(d.scores,omit,1),np.delete(d.grade(),omit,1))
        score,eps=e.fit(w[None])
        out[d.systems[omit]]=dict(
            scores={k:score[k][0].tolist() for k in RULES},
            choice={k:int(choose(score[k])[0]) for k in RULES},threshold=eps[0].tolist())
    return out

def selected():
    full=verify()
    panels={}
    for d in samples('select'):
        if d.year!='wmt25' or d.unit!='esa':continue
        orig=full['panels'][d.key]
        assert orig['fingerprint']==d.fingerprint()
        w=group_weights(d.groups)
        omit=models(d,w)
        a={k:orig['choices'][k]['choice'] for k in RULES}
        info=dict(fingerprint=d.fingerprint(),calls=len(w)*len(d.models)*(len(d.systems)-1),
                  labels=len(w)*(len(d.systems)-1),full=a,omit=omit)
        panels[d.key]=info
        print(d.lp,[(k,d.models[a[k]],d.models[omit['Shy']['choice'][k]],
            sum(int(u['choice'][k]!=a[k]) for u in omit.values())) for k in ['Pair','Full']],flush=True)
    assert len(panels)==14
    return dict(job=os.environ['SLURM_JOB_ID'],lock=sha(SEL),plan=sha(ADMIT),code=sha(Path(__file__)),panels=panels)

def check_admission(path=IDS):
    d=json.loads(path.read_text());a=json.loads(SEL.read_text())
    assert d['plan']==sha(ADMIT) and d['code']==sha(Path(__file__)) and d['lock']==sha(SEL)
    assert len(d['panels'])==14
    for k,m in d['panels'].items():
        y=a['panels'][k]
        assert 'wmt25' in k and 'esa' in k
        assert set(m['omit'])==set(y['systems']) and m['fingerprint']==y['fingerprint']
        for rule in RULES:
            assert m['full'][rule]==y['choices'][rule]['choice']
            for s,u in m['omit'].items():
                score=np.array(u['scores'][rule])
                assert len(score)==y['j'] and u['choice'][rule]==choose(score)
        assert m['calls']==y['j']*m['labels']==y['j']*(y['t']-1)*y['n']
    return d

if __name__=='__main__':
    file=Path(os.environ['RANK_PRIVATE'])/IDS.name
    save(file,selected())
    d=check_admission(file)
    print('checked',sum(len(x['omit']) for x in d['panels'].values()))
