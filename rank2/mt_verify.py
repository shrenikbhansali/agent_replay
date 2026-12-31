"""Validate exported aggregates against commitments and identities, without loading grades."""
from rank2.mt_data import ROOT,sha,SEL,ENROLL
from rank2.mt_lock import verify
from rank2.mt_select import VARIANTS
from rank2.label_run import LOCK as LABELS
from rank2.label_cross import LOCK as CROSS
from pathlib import Path
import numpy as np
import json,sys

RESULT=ROOT/'rank2/evidence/mt_assess.json'

def check(f=RESULT):
    record=json.loads(Path(f).read_text())
    assert set(record['analyses'])==set(VARIANTS) and record['draws']==16384 and record['seed']==2026123101
    for name,v in record['code'].items():assert sha(ROOT/'rank2'/name)==v
    assert record['locks']==[sha(q) for q in (SEL,ENROLL,LABELS,CROSS)]
    en=json.loads(ENROLL.read_text())['panels']
    grade=json.loads((ROOT/'rank2/evidence/mt_labels_assess.json').read_text())['panels']
    selection=verify()
    for variant,q in record['analyses'].items():
        base=selection['panels'] if variant=='main' else selection['variants'][variant]
        assert set(q['panels'])==set(base)
        for key,z in q['panels'].items():
            b=base[key]
            assert z['models']==b['models'] and z['variant']==variant and z['unit']==b['unit']
            assert z['actions']=={v:x['choice'] for v,x in b['choices'].items()}
            assert z['rater']=={'first':2,'second':1}.get(variant,0)
            if variant=='main' and key in grade:assert grade[key]['hash']==z['fingerprint']
            meta=en[key]['assess']
            if variant not in ('noblank','nospeech'):
                assert meta['n']==z['n'] and z['documents']==meta['components']
            scores={k:v['value'] for k,v in z['scores'].items()}
            raw=np.array(z['curves'])
            assert raw.shape==(z['j'],z['t'])
            for name,idx in z['actions'].items():
                assert abs(raw[idx,-1]-scores[name])<1.e-9
                assert abs(z['oracle_regret'][name]-(raw[:,-1].max()-raw[idx,-1]))<1.e-9
            assert abs(scores['Full']-scores['Pair']-z['primary']['value'])<1.e-9
            assert -1.e-10<=scores['Improved']+scores['Harmed']<=scores['SystemChange']+1.e-9<=1+2.e-9
        for name,v in q['summary'].items():
            y,u=name.split('-')
            items=[z for z in q['panels'].values() if z['unit']==u and y in (z['year'],'both')]
            assert len(items)==v['panels'] and v['rows']==sum(z['n'] for z in items)
            assert v['switch']==sum(z['actions']['Full']!=z['actions']['Pair'] for z in items)
            for arm,stat in v['scores'].items():
                assert abs(stat['value']-np.mean([z['scores'][arm]['value'] for z in items]))<1.e-9
            x=v['primary']['value']
            assert abs(x-v['versusPair']['Two']['value']-v['full_two']['value'])<1.e-9
            if variant=='main':
                assert np.allclose(v['primary']['ci'],v['resampled']['base']['ci'],rtol=0,atol=1.e-10)
                for arm,stat in v['forecast'].items():
                    d=[z['forecast']['gain'][arm]-z['primary']['value'] for z in items]
                    assert abs(stat['mae']-np.mean(np.abs(d)))<1.e-10
    return record

if __name__=='__main__':
    record=check(*sys.argv[1:])
    print('PASS',record['job'],record['groups'])
    for v,q in record['analyses'].items():
        for n,s in q['summary'].items():
            if v=='main' or n=='both-esa':
                e=s['primary']
                print(v,n,s['rows'],s['switch'],s['positive'],s['negative'],*np.round([e['value']]+e['ci']+e['delete'],4))
