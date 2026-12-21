"""Public tasks and success traces for native trials. Only the runner loads games."""
from skill_search import ROOT,DST,VOC,ghash,sha,load as read,prior,Task,ti,li,T,L,names,locations
from pathlib import Path
import numpy as np,json
HERE=DST/'native435'
PUB=HERE/'requests.json'
BOOT=HERE/'bootstrap.json'
CAP=10
SEED=435
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    payload=(json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
    if p.exists():assert p.read_bytes()==payload
    else:p.write_bytes(payload)
    return sha(p)
def files():
    return [ROOT/'notes'/n for n in ('435_native_pre.md','236_native_pre.md','227_observations.md')]+[
        ROOT/'src'/p for p in ('native435.py','skill_nouns.py','skill_rooms.py','skill_search.py','lesson_native.py')]
def marks():return {p.name:sha(p)for p in files()+[VOC]}
def requests():
    q=read(PUB)
    assert q['files']==marks()and q['cap']==CAP and q['seed']==SEED
    assert len(q['text'])==3485 and q['boot']+q['trial']+q['dev']==list(q['text'])
    return q
def bootstrap():
    q=requests();b=read(BOOT)
    assert b['public']==sha(PUB)and b['files']==marks()and set(b['wins'])<=set(q['boot'])
    for u,z in b['wins'].items():
        assert z['agent']=='old'and z['status']['win']and z['status']['commands']==len(z['log'])<=CAP
        assert z['log'][-1][-1]and not any(y for _,_,y in z['log'][:-1])
    return q,b['wins']

