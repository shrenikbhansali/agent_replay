"""Public fourth-stage prompts, prior adapters and allowed name prefixes. No probe answers."""
import sqlite3,sys,os,time,collections,itertools
import serve834 as menus
import serve842 as orders
import input863 as old
from input863 import ROOT,Path,sha,hx,load,put,panel,t,trie,gen
DOC=ROOT/'notes/912_pre.md'
OUT=ROOT/'results/program/913'
STUDIES={'A':menus,'O':orders}
ARMS=menus.ARMS
VIEWS=menus.src.VIEWS
assert tuple(VIEWS)==tuple("DFRL")
def loc(m,s):return OUT/(m+s+'.json')
def pins(m,s):
    u=STUDIES[s];a=u.config(m,'0','B')
    p=u.pins(a)
    for d in [DOC,Path(__file__),Path(old.__file__),Path(trie.__file__),Path(trie.raw.__file__),Path(trie.spec.__file__)]:
        p['files'][str(d.resolve().relative_to(ROOT))]=sha(d)
    return p
def adapter(m,s,v):
    u=STUDIES[s];a=u.config(m,'0',v);f=u.dest(a)/'checked.json';z=load(f)
    d,r=u.origin(a,z['job'])
    assert sha(d/'sealed.json')==z['digest']
    p=menus.prior.path(d,3);assert sha(p)==r['adapters'][3]
    return dict(check=sha(f),job=r['job'],file=str(p.relative_to(ROOT)),adapter=r['adapters'][3],seed=a.seed)
def inputs(tok,m,s):
    u=STUDIES[s];a=u.config(m,'0','B')
    _,tails,_,info=old.inputs(tok,s)
    names=menus.src.old.state(3)[0]
    assert info['names']==list(map(hx,names))and info['tails']==hx(tails)
    held=sorted(r['key']for j in range(4)for r in menus.src.old.get('public',j))
    store={r['key']for r in menus.src.memory(3)}
    assert len(held)==len(set(held))==800 and len(store)==100 and store.isdisjoint(held)
    msgs,routes=u.src.questions(a,3)
    assert set(routes)==store|set(held)
    indexes=[routes[k][v]for k in held for v in VIEWS]
    seq=tok([gen.chat(tok,msgs[k])for k in indexes],add_special_tokens=False).input_ids
    assert len(seq)==len(set(indexes))==3200 and max(map(len,seq))+sum(map(len,tails))<3980
    if s=='O':
        for i in range(0,len(seq),4):
            for j in (i,i+2):assert collections.Counter(seq[j])==collections.Counter(seq[j+1])
    groups=list(trie.groups(seq,tails))
    meta=dict(names=info['names'],keys=held,index=hx(indexes),routes=hx(routes),inputs=hx(seq),tails=hx(tails),
              lengths=info['lengths'],edges=info['edges'],groups=hx(groups),fee=trie.costs(seq,tails,groups),
              training=info['training'],digests=hx([hx(x)for x in seq]))
    return seq,tails,groups,meta
def run(m,s):
    start=time.monotonic()
    sig=pins(m,s);u=STUDIES[s]
    tok=panel.FixedSize(t.tokenizer(m))
    seq,tails,groups,meta=inputs(tok,m,s);tok.check()
    trace=[(len(x),hx(x))for x in seq]
    models={}
    for v in ARMS:
        models[v]=adapter(m,s,v)
        q,b,z=u.access(u.config(m,'0',v))
        assert z==models[v]['check']
        d=q[-1];assert hx(d['routes'])==meta['routes']
        r=[d['proposals'][d['routes'][k][h]]for k in meta['keys']for h in VIEWS]
        assert [(p['inputs'],p['digest'])for p in r]==trace
        print('matched',m,s,v,len(r),round(time.monotonic()-start,2),flush=True)
    assert len({d['adapter']for d in models.values()})==7 and pins(m,s)==sig
    OUT.mkdir(parents=True,exist_ok=True)
    print('verified',m,s,meta['fee'],put(loc(m,s),dict(m=m,s=s,sig=sig,job=os.environ['SLURM_JOB_ID'],
        models=models,meta=meta)),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m,s in itertools.product(['olmo7','olmo1'],STUDIES):run(m,s)
