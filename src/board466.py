"""Create evaluation inputs from the public portion of 465. No world data, target SQL or outcomes."""
import agent_signals
from board462 import retrieve,bank
from refresh import BANK
from world465 import PUB,ROOT,read,write,sha,h
from moresamples import prior,SEEDS
from pathlib import Path
import numpy as np,sys,os
OUT=ROOT/'results/program/466'
DOC=OUT/'inputs.json'
MODELS=('olmo7','olmo1','zd')
def sources():
    return [PUB,ROOT/'notes/466_pre.md',BANK,*[ROOT/'src'/(n+'.py')for n in ('board466','board462','world465','moresamples','refresh')]]
def load():
    doc=read(DOC)
    assert doc['files']=={p.name:sha(p)for p in sources()}
    return doc
def tok(model):
    from transformers import AutoTokenizer
    z=AutoTokenizer.from_pretrained(str(ROOT/'models'/model),trust_remote_code=False,local_files_only=True)
    if z.pad_token_id is None:z.pad_token=z.eos_token
    return z
def build():
    from sql_write import pack
    os.umask(0o077)
    base=read(PUB)['tasks']
    assert len(base)==360
    rows={u:dict(q=b['q'],db=b['db'],prompts={'B':b['prompt']}) for u,b in base.items()}
    a,b=bank()
    retrieve(rows,a,b)
    ids=sorted(rows,key=h)
    sims=np.stack([q['sim']for q in rows.values()])
    print('mean sim',sims.mean(0))
    labels={}
    for model in MODELS:
        tr=tok(model)
        for s,t in [(' no',' yes'),('No','Yes'),('A','B'),('0','1'),('a','b')]:
            y=tr([s,t],add_special_tokens=False).input_ids
            if len(y[0])==len(y[1])==1 and y[0]!=y[1]:labels[model]=[s,t];break
        print(model,labels[model],tr.eos_token_id,tr.pad_token_id,flush=True)
        for g in ('B','N0','N1','N2'):
            z=pack([(u,rows[u]['prompts'][g])for u in ids],tr,3936)
            sizes=[len(y)for u,y in z]
            print(g,len(z),min(sizes),np.mean(sizes),max(sizes),flush=True)
    print('ready',write(DOC,dict(files={q.name:sha(q)for q in sources()},rows=rows,ids=ids,labels=labels)))
if __name__=='__main__':build()
