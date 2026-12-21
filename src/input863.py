"""Build blank and practice-only inputs. Certify prior weights without reading their generated calls."""
import sqlite3,os,sys,collections,itertools
import refit747 as fitted
import trie730 as trie
from refit747 import ROOT,Path,load,sha,hx,put,gen,panel,t,src as stream
DOC=ROOT/'notes/863_pre.md'
OUT=ROOT/'results/program/863'
MODELS=('olmo7','olmo1','olmo13','zd')
def pins(m):
    a=stream.config(m,'O1','B')
    sig=fitted.pins(a)
    for p in (DOC,Path(__file__),Path(fitted.__file__),Path(trie.__file__),Path(trie.spec.__file__),Path(trie.raw.__file__)):
        sig['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return sig
def adapter(m,h,v):
    a=stream.config(m,h,v)
    f=fitted.dest(a)/'checked.json'
    r=load(f);d,z=fitted.origin(a,r['job'])
    assert r['digest']==sha(d/'sealed.json')
    p=fitted.path(d,3)
    assert sha(p)==z['adapters'][3]
    return dict(check=sha(f),adapter=z['adapters'][3],file=str(p.relative_to(ROOT)),job=r['job'])
def inputs(tok,kind):
    assert kind in ('O','A')
    names,train=stream.old.state(3)[:2]
    tails=tok(names,add_special_tokens=False).input_ids
    assert len(names)==len(set(map(tuple,tails)))==50 and all(tails)
    for u,v in zip(names,tails,strict=True):assert tok.decode(v,clean_up_tokenization_spaces=False)==u
    starts=[' {',' {}',' {"']
    edges=tok(starts,add_special_tokens=False).input_ids
    assert len(set(map(tuple,edges)))==3 and all(len(x)==1 for x in edges)
    edges=[x[0]for x in edges]
    for suffix in [' {}',' {"x":"a"}']:
        valid=tok([u+suffix for u in names],add_special_tokens=False).input_ids
        assert all(y[:len(x)]==x and y[len(x)]in edges for x,y in zip(tails,valid,strict=True))
    for a,b in itertools.permutations(tails,2):
        if a==b[:len(a)]:assert b[len(a)]not in edges
    labels=tok([stream.old.call(x)for x in train],add_special_tokens=False).input_ids
    assert len(labels)==1200
    support=collections.Counter()
    for r,y in zip(train,labels,strict=True):
        x=tails[names.index(r['action'])]
        assert y[:len(x)]==x and y[len(x)]in edges
        support[str(y[len(x)])]+=1
    neutral=trie.spec.NEUTRAL
    assert neutral==('N/A','','[MASK]')
    store=sorted(stream.train.memory(3),key=lambda x:x['key'])
    assert collections.Counter(x['action']for x in store)=={u:2 for u in names}
    index=[names.index(x['action'])for x in store]
    texts=[*neutral,*[x['q']for x in store]]
    msg=[stream.render(kind,3,q,b)for b in (0,1)for q in texts]
    seq=tok([gen.chat(tok,q)for q in msg],add_special_tokens=False).input_ids
    assert len(seq)==206 and max(map(len,seq))+sum(map(len,tails))<3980
    if kind=='O':assert [len(x)for x in seq[:103]]==[len(x)for x in seq[103:]]
    groups=list(trie.groups(seq,tails))
    fee=trie.costs(seq,tails,groups)
    meta=dict(names=list(map(hx,names)),index=index,archive=hx([x['key']for x in store]),inputs=hx(seq),tails=hx(tails),
        lengths=list(map(len,tails)),edges=edges,groups=hx(groups),fee=fee,training=dict(support),blank_cost=sum(len(x)for x in seq[:3]+seq[103:106]))
    return seq,tails,groups,meta
def loc(m):return OUT/(m+'.json')
def run(m):
    job=os.environ['SLURM_JOB_ID'];sig=pins(m)
    tok=panel.FixedSize(t.tokenizer(m))
    meta={h:inputs(tok,h)[-1]for h in 'OA'};tok.check()
    models={}
    for h in 'OA':
        for r in ('123'if m=='olmo7'else'1'):
            models[h+r]={v:adapter(m,h+r,v)for v in stream.CELLS}
            assert len({a['adapter']for a in models[h+r].values()})==7
    assert sig==pins(m)
    OUT.mkdir(parents=True,exist_ok=True)
    print('verified',m,meta['O']['fee'],meta['A']['fee'],put(loc(m),dict(job=job,sig=sig,info=meta,models=models)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in MODELS:run(m)
