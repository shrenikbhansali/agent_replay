"""366. Change exemplar context on the prefix, preserving every approved target and position."""
from refresh import ROOT,HOME,DEST363 as D,get,inputs as old,SEED,TASKS,BANK,read,write,sha,retrieve,public,normalize,multiple,hashed
from pathlib import Path
import sys
DATA=D/'contexts366.json'
VARS=('M','X','DM')
TYPES='DMX'
def files():
    return old()+[BANK,TASKS,ROOT/'notes'/'366_prompt_pre.md',ROOT/'src'/'contextbank.py']
def create():
    v=public();source=get(BANK)['examples'];db=v['work']
    keys=[x[0]for x in source]
    assert len(keys)==len(set(keys))==2271
    matches,random=retrieve(v,keys,keys);queries={u:[db[u]['q'],q]for u,p,q in source}
    half=set(sorted(keys,key=lambda u:hashed('366|'+u))[:len(keys)//2])
    assert all(set(d)==set(keys)for d in (matches,random))
    panel={};tables={}
    for u,p,q in source:
        panel[u]=dict(D=p)
        for kind,addresses in [('M',matches),('X',random)]:
            selected=addresses[u]
            assert len({db[j]['db']for j in [u]+selected})==4 and u not in selected
            assert all(normalize(db[j]['q'])!=normalize(db[u]['q'])for j in selected)
            panel[u][kind]=multiple([queries[j]for j in selected],p)
        panel[u]['DM']=panel[u]['M'if u in half else'D']
    return dict(inputs={p.name:sha(p)for p in files()},examples=source,prompts=panel,matches=matches,random=random)
def records(v,data=None):
    if data is None:data=read(DATA)
    assert data['inputs']=={p.name:sha(p)for p in files()}
    return [[u,data['prompts'][u][v],q]for u,p,q in data['examples']]
def save():
    from transformers import AutoTokenizer
    from schoollm import tokenize
    data=create()
    assert records('D',data)==get(BANK)['examples']
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo1'),trust_remote_code=False,local_files_only=True)
    for v in ('D',)+VARS:
        book=tokenize(tok,records(v,data))
        if v=='D':base=[(u,r)for u,q,r in book]
        assert [(u,r)for u,q,r in book]==base
        print('tokens',v,len(book),sum(len(q)for u,q,r in book),sum(len(r)for u,q,r in book),max(len(q)+len(r)for u,q,r in book))
    assert not DATA.exists()
    print('frozen',write(DATA,data))
if __name__=='__main__':save()
