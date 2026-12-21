"""Reconstruct exactly the two valid 747 deployment prompts per query, without looking up target calls."""
import sqlite3,sys,os
import read864 as raw
from read864 import ROOT,Path,sha,hx,put,load,stream,source,panel,t,trie
from input863 import gen
OUT=ROOT/'results/program/870'
DOC=ROOT/'notes/870_pre.md'
def loc(m):return OUT/(m+'.json')
def stamp(m):
    z=raw.stamp(m)
    for p in (Path(__file__),DOC,stream.data.OUT/'questions.json'):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def inputs(tr,m,kind):
    prior=load(source.loc(m))
    _,tails,_,meta=raw.protocol(m).inputs(tr,kind)
    assert meta==prior['info'][kind]
    a=stream.config(m,kind+'1','B')
    msgs,links=stream.questions(a,3)
    cert=load(stream.loc(m))['read'][kind]
    assert len(msgs)==2338 and len(links)==1169 and stream.train.EVAL==('full','blank')
    keys=sorted(links)
    sequence=[links[k][display]for display in ('blank','full')for k in keys]
    assert len(set(sequence))==len(sequence)==len(msgs)
    seq=tr([gen.chat(tr,msgs[p])for p in sequence],add_special_tokens=False).input_ids
    assert cert==dict(msgs=hx(msgs),links=hx(links),n=len(msgs),tokens=sum(map(len,seq)))
    if kind=='O':assert list(map(len,seq[:1169]))==list(map(len,seq[1169:]))
    assert min(map(len,seq))>0 and max(map(len,seq))+sum(map(len,tails))<3980
    bins=list(trie.groups(seq,tails))
    fee=trie.costs(seq,tails,bins)
    info=dict(keys=hx(keys),order=hx(sequence),inputs=hx(seq),messages=cert,
         tree=hx(meta),groups=hx(bins),fee=fee,review=hx(links))
    return seq,tails,meta,bins,keys,info
def run(m):
    job=os.environ['SLURM_JOB_ID'];sig=stamp(m)
    tok=panel.FixedSize(t.tokenizer(m))
    info={k:inputs(tok,m,k)[-1]for k in 'OA'}
    assert info['O']['keys']==info['A']['keys']
    tok.check()
    assert stamp(m)==sig
    OUT.mkdir(exist_ok=True,parents=True)
    print('verified',m,{k:v['fee']for k,v in info.items()},put(loc(m),dict(job=job,sig=sig,info=info)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in source.MODELS:run(m)
