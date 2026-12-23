"""Recover 17 matched substitutes from previously scored training data only."""
from pathlib import Path
import os,sys,sqlite3
import sqlbank1194 as bank
from bxproof import ROOT,sha,load,freeze
from trace499 import hx
OUT=ROOT/'results/program/1209'
ORIGINAL=OUT/'declaration.json'
REASON=OUT/'collision.json'
PATCH=ROOT/'notes/1209_amendment.md'
INDEX=OUT/'replacement.json'
PROOF=OUT/'replacement_verified.json'
SNAPSHOT=ROOT/'directions/assisted-practice/experiments/initial1209.zip'
def sources():
    return {str(k.relative_to(ROOT)):sha(k)for k in (Path(__file__),Path(bank.__file__),
           ORIGINAL,REASON,PATCH,SNAPSHOT,bank.INDEX,bank.BANK,bank.ADVICE)}
def construct():
    assert not os.environ.get('SLURM_JOB_GPUS')
    assert sha(ORIGINAL)=='fb3a443a5bfe36f3c75025fddc9612aa436e3b0f31d3c1ddffbb0c2f3498c2ca'
    assert sha(SNAPSHOT)=='24ce1dace05e64e2690678c79d5403810119125b17f01c1ac2aa0d528e1670de'
    collision=load(REASON)
    assert collision['registered']==sha(ORIGINAL)and collision['name']=='formula_1'
    assert collision['matching_fields']==13 and collision['training']==17
    cat,pool,other,text,lessons=bank.resources()
    goals,advice,passed,meta,counts=bank.proposals()
    assert text==advice and meta==load(bank.INDEX)['metadata']
    assert all(passed[m]<=set(pool)for m in passed)
    eligible=set.intersection(*passed.values())
    assert len(eligible)==948
    rank=bank.ranked(list(pool.values()),eligible)
    selected=[row['id']for row in lessons['both']]
    assert selected==rank[:768]
    def dropped(k):return pool[k]['db']==collision['name']
    def agreement(k):return text['o37'][k]==text['qwen3'][k]
    extra=[k for k in rank[768:]if not dropped(k)]
    edited=[];order=[]
    for i,k in enumerate(selected):
        replacement=k
        if dropped(k):
            replacement=next(r for r in extra if agreement(r)==agreement(k))
            extra.remove(replacement)
            edited.append(dict(index=i,old=hx(k),replacement=hx(replacement),same=agreement(k)))
        assert agreement(replacement)==agreement(k)and not dropped(replacement)
        order.append(replacement)
    assert len(edited)==17 and len(order)==len(set(order))==768
    assert len(set(order)&set(selected))==751 and set(order)<=eligible
    assert sum(map(agreement,order))==173
    return dict(order=order,original=hx(selected),amended=hx(order),fit=768,retained=751,replacements=edited,
              unique_db=len({pool[k]['db']for k in order}),identical=173,different=595,sources=sources())
def rebuild():
    rec=construct();job=os.environ['SLURM_JOB_ID']
    print('paired answers',rec['retained'],rec['identical'],rec['different'],rec['unique_db'],flush=True)
    if INDEX.exists():
        first=load(INDEX)
        assert first.pop('job')!=job and first==rec
        freeze(PROOF,dict(job=job,receipt=sha(INDEX),new=rec['amended'],sources=rec['sources']))
    else:freeze(INDEX,dict(rec,job=job))
def resources():
    r=load(INDEX);check=load(PROOF)
    assert sha(INDEX)==check['receipt']and check['job']!=r['job']
    assert r['sources']==sources()==check['sources']and hx(r['order'])==check['new']
    cat,pool,other,text,lessons=bank.resources()
    assert hx([x['id']for x in lessons['both']])==r['original']
    assert all(pool[k]['db']!='formula_1'for k in r['order'])
    selected=[dict(id=k,target={m:text[m][k]for m in bank.MODELS})for k in r['order']]
    assert len(selected)==768
    return cat,pool,other,text,dict(lessons,both=selected)
def evidence():
    return {**sources(),**{str(k.relative_to(ROOT)):sha(k)for k in (INDEX,PROOF)}}
if __name__=='__main__':
    os.umask(0o077);assert sys.argv[1:]==['rebuild'];rebuild()
