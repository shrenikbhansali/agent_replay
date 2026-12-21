"""Controlled language variants for the same 120 training-source household probes."""
import sqlite3,os,sys
import course597 as data
from course597 import ROOT,Path,put,sha,hx,load,lang,lib,audit,lessons,wording
OUT=ROOT/'results/program/600'
def pins():return dict(script=sha(Path(__file__)),initial=sha(data.LOCK),protocol=data.pins())
def public(language):
    assert language in ('T','1','2')
    p=OUT/language
    doc=load(p/'verified.json')
    assert doc['pins']==pins()and doc['requests']==sha(p/'requests.json')
    items=load(p/'requests.json')
    assert len(items)==120
    return items,sha(p/'verified.json')
def generate(language):
    assert language in ('T','1','2')
    sig=pins()
    main=data.evaluation()
    groups,desc=audit.enrolled()
    keys=groups['probe']
    assert list(map(hx,keys))==[x['key']for x in main]
    rows=[]
    with lang.live_language(language)('home',keys)as env:
        for offset,b in lang.core.slices(keys,'home'):
            init=env.start(b)
            for k,(q,x)in zip(b,init):
                old=main[len(rows)]
                assert x['score']==0 and not x['end']
                assert data.scene(x['obs'])==old['places'] and old['key']==hx(k)
                assert q==lessons.text(desc[old['key']],language)
                values=dict(x,obs=wording.amended(x['obs'],q,old['q']))
                assert hx(values)==old['reset']
                rows.append(dict(key=hx(k),q=q,places=data.scene(x['obs']),reset=hx(x)))
            env.finish()
    assert sig==pins()
    p=OUT/language
    print('verified',language,put(p/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],requests=put(p/'requests.json',rows),pins=sig)),flush=True)
    assert public(language)[0]==rows
if __name__=='__main__':
    os.umask(0o077)
    for langid in sys.argv[1:]:generate(langid)
