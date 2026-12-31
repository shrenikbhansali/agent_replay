"""HELM grade gate. First replay all five score banks for every judge."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from rank2 import helm_enroll as e, helm_stage as h, helm_score as s, helm_encode as enc
from rank2.acquire import ROOT,sha
from rank2.encode import BASE, CAP, sig
from rank2.mt_eval import group_weights

LOCK=ROOT/'prereg/rank2_helm_forecast.json'
METRIC='quasi_exact_match'
DIRECT=enc.DIRECT
REWARDS=enc.REWARDS
FAMILIES={'rm':REWARDS,'direct':DIRECT}
SUITES=enc.SUITES

def pins():
    files=[ROOT/'rank2'/f'{k}.py' for k in (
        'helm_panel','information','helm_tulu','helm_fit','helm_controls','helm_lexical','helm_assess','helm_encode',
        'helm_enroll','helm_stage','helm_score','menu','mt_eval','mt_inference',
        'route','expansion','identity_fit','identity_data','expansion_assess')]
    files.extend(ROOT/'prereg'/('rank2_helm_'+tag+'.md') for tag in
                 ['design','scoring','enrollment','details','lexical'])
    files.extend([e.MANIFEST,h.MANIFEST])
    files.extend(f(tag) for f in [s.report,enc.target] for tag in enc.TAGS)
    return {str(p.relative_to(ROOT)):sha(p) for p in files}

def read_scores():
    assert __debug__
    z,ids=e.enrollment()
    scores={k:{} for k in SUITES};clip={k:{} for k in SUITES}
    assert z['screen']['components']>=600 and not z['screen']['descriptive_only']
    for tag in enc.TAGS:
        evidence=json.loads(s.report(tag).read_text())
        banks,record=s.process(tag)
        assert record==evidence and list(banks)==SUITES
        for k,(x,l) in banks.items():
            assert x.shape==l.shape==(len(ids['select']),len(h.MODELS))
            assert np.isfinite(x).all() and record['cells'][k]['parity']['pearson']>=.98
            scores[k][tag]=x
            clip[k][tag]=l>CAP
    q,p,complete,masks,banks=e.read_banks()
    for slug in SUITES:
        file=BASE/z['job']/(slug+'.jsonl')
        with file.open() as fp:
            for r,line in zip(e.make_rows(slug,ids,q,p,banks),fp,strict=True):
                assert json.loads(line)==r
    return ids,scores,clip,masks,p,banks

def numeric(pairs):
    result={}
    for k,v in pairs:
        if k in result:raise ValueError('duplicate key')
        if isinstance(v,h.NumberToken) and k in ('count','train_trial_index'):
            v={'0':0,'0.0':0,'1':1,'1.0':1}.get(v,-1)
        result[k]=v
    return result

def column(raw,all_ids,want):
    # Caller selects the allowed ids *before* asking for these three values.
    rows=json.loads(raw,parse_int=h.NumberToken,parse_float=h.NumberToken,
                    parse_constant=lambda _:None,object_pairs_hook=numeric)
    index,report=h.index_records(rows,set(all_ids))
    assert set(want)<=set(index)
    assert report['usable']>=len(want)
    out=np.empty((len(want),len(h.METRICS)))
    for i,k in enumerate(want):
        for j,m in enumerate(h.METRICS):
            item,=[t for t in index[k]['stats'] if t['name']['name']==m]
            assert item['count']==1 and isinstance(item['mean'],h.NumberToken)
            out[i,j]=float(item['mean'])
            if m in ('exact_match',METRIC):assert out[i,j] in (0.,1.)
    assert np.isfinite(out).all() and out.min()>=0 and out.max()<=1
    return out

@dataclass
class Side:
    index: np.ndarray
    groups: np.ndarray
    donors: np.ndarray
    full: np.ndarray
    answers: dict
    passage: dict
    scores: dict
    fits: dict
    grades: object=None
    @property
    def w(self):return group_weights(self.groups)
    @property
    def y(self):return {k:z[METRIC] for k,z in self.grades.items()}
    def signature(self):
        return dict(rows=len(self.index),groups=len(set(self.groups)),donors=len(set(self.donors)),
                    index=sig(self.index.astype('<i4')),
                    scores={k:{tag:sig(x) for tag,x in d.items()} for k,d in self.scores.items()},
                    grades=None if self.grades is None else
                    {k:{m:sig(v) for m,v in r.items()} for k,r in self.grades.items()})

def panel():
    ids,scores,clip,masks,p,banks=read_scores()
    ix=np.asarray(ids['indices'])
    donor=np.asarray(ids['distractor'])
    sel=np.array(ids['select'])
    def make(keep):
        co=ix[keep]
        full=np.asarray(masks['o']['contains_input'])[co].all(1)
        ans={k:[a[i][1] for i in co] for k,a in banks.items()}
        passage={'e':[p[i] for i in co],'w':[p[i] for i in donor[keep]]}
        sub={k:{tag:x[keep] for tag,x in z.items()} for k,z in scores.items()}
        fits={k:~np.stack([a[keep] for a in z.values()]).any((0,2)) for k,z in clip.items()}
        return Side(co,np.array(ids['groups'])[keep],np.array(ids['wrong_groups'])[keep],
                    full,ans,passage,sub,fits)
    a=make(sel);b=make(~sel)
    assert not set(a.groups)&set(b.groups) and not set(a.donors)&set(b.donors)
    return a,b

def _open(side,history,authenticated=None):
    assert __debug__ and side.grades is None
    z,ids=e.enrollment()
    keep=np.asarray(ids['select'])==history
    assert np.array_equal(side.index,np.array(ids['indices'])[keep])
    if not history:
        assert authenticated and sha(LOCK)==authenticated
        seal=json.loads(LOCK.read_text())
        assert seal['sealed'] is True and seal['pins']==pins()
        assert side.signature()==seal['assessment']
    grades={}
    for origin,mode in zip('co',h.MODES):
        names=h.ids(mode)['ids']
        want=[names[i] for i in side.index]
        y=np.stack([column(h.payload(mode,model,'per_instance_stats.json'),names,want)
                    for model in h.MODELS],axis=1)
        assert y.shape==(len(want),len(h.MODELS),len(h.METRICS))
        grades[origin]={m:y[:,:,j].copy() for j,m in enumerate(h.METRICS)}
    if not history:assert sha(LOCK)==authenticated
    side.grades=grades
    return side

def history():
    provenance=pins()
    a,b=panel()
    assert provenance==pins()
    return _open(a,True),b,provenance

def assess():
    from rank2.helm_fit import forecast
    from rank2.identity_aux import compare
    digest=sha(LOCK);lock=json.loads(LOCK.read_text());lock.pop('job')
    assert lock['sealed'] and lock['assessment']['grades'] is None and lock['pins']==pins()
    a,b,z=history()
    compare(lock,forecast(a,b,z))
    assert sha(LOCK)==digest and z==pins()
    return a,_open(b,False,digest),digest,lock
