"""Test action identifiers against every tokenizer and assistant boundary before reading a game."""
import sqlite3,sys,string,os,json,itertools
from trace499 import ROOT,sha,put,Path,hx
from grid507 import render,MODELS
OUT=ROOT/'results/program/517'
KEYS=OUT/'alphabet.json'
def find(m):
    from transformers import AutoTokenizer
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    cands=list(string.ascii_uppercase)+[''.join(x)for x in itertools.product(string.ascii_uppercase,repeat=2)]
    msgs=[render(tr,t)for t in ('select a command','Go to a kitchen.', 'Click to see product details.','搜索')]
    bases=tr(msgs,add_special_tokens=False,return_attention_mask=False).input_ids
    specs=[k if m=='zd'else ' '+k for k in cands]
    raw=tr(specs,add_special_tokens=False,return_attention_mask=False).input_ids
    withid=[tr([p+' '+k for k in cands],add_special_tokens=False,return_attention_mask=False).input_ids for p in msgs]
    tab={}
    for j,(k,q)in enumerate(zip(cands,raw)):
        if len(q)==1 and all(z[j]==a+q for z,a in zip(withid,bases)):tab[k]=q[0]
    assert len(set(tab.values()))==len(tab)
    print('size',m,len(tab))
    return tab
def pins():
    return {str(f.relative_to(ROOT)):sha(f)for f in [Path(__file__),ROOT/'src/grid507.py',*[ROOT/f'env/{m}.json'for m in MODELS]]}
def main():
    table={m:find(m)for m in MODELS}
    common=[k for k in table['olmo1']if all(k in t for t in table.values())]
    print('common',len(common),common[:40])
    assert len(common)>=96
    assert common[:26]==list(string.ascii_uppercase)
    print(put(KEYS,dict(names=common,pins=pins(),job=os.environ['SLURM_JOB_ID'],
              ids={m:[z[k]for k in common]for m,z in table.items()})))
if __name__=='__main__':
    os.umask(0o077);main()
