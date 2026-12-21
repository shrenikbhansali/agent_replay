"""Causal name scoring inputs. No assessment references or API execution."""
import sqlite3,sys,os,math,itertools,functools,collections
import interface719 as reader
from interface719 import src,ROOT,Path,hx,put,sha,load,gen,t,panel
OUT=ROOT/'results/program/722'
DOC=ROOT/'notes/722_pre.md'
NEUTRAL=('N/A','','[MASK]')
def info(m,ds,o):
    return OUT/m/(ds+o+'.json')
def stamp(m,ds,o):
    sig=src.pins(m,ds,o)
    for f in (Path(__file__),Path(reader.__file__),DOC,src.loc(m,ds,o)):
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def records(ds,o):
    catalogs,changes,mem,questions=src.source(ds,o)
    n=len(catalogs)
    first={}
    for j,x in enumerate(catalogs):
        for name in src.names(ds,x):first.setdefault(name,j)
    names=sorted(first);ages=[first[k]for k in names]
    assert set(ages)<=set(range(n)) and len(set(ages))>=2
    if ds=='ste':assert set(ages)==set(range(n))
    # A release can introduce a different signature without a new name.
    roster={src.at(n,i):menu for i,menu in enumerate(catalogs)}
    roster.update(none=[],reverse=list(reversed(catalogs[-1])))
    assert len({hx(x)for x in roster.values()})==n+2
    def placeholder(v):return {'q':v}if ds=='ste'else{'text':[['USER',v]]}
    rows=[]
    for part,batch in [('neutral',[placeholder(x)for x in NEUTRAL]),('prior',mem),('probe',questions)]:
        for i,x in enumerate(batch):
            key=str(i)if part=='neutral'else x['key']
            public={k:x[k]for k in ('q',)if k in x}if ds=='ste'else {'text':x['text']}
            assert len(public)==1
            rows.append((part,key,public))
    assert len(rows)==len({k for part,k,x in rows})
    keys=[];texts=[]
    for view,menu in roster.items():
        for part,k,x in rows:
            keys.append((view,part,k));texts.append(src.encode(ds,x,menu,[]))
    assert len(keys)==len(set(keys))==len(roster)*len(rows)
    return names,ages,roster,keys,texts
def build(tok,ds,o):
    names,ages,roster,keys,texts=records(ds,o)
    suffix=tok(names,add_special_tokens=False).input_ids
    assert len(suffix)==len(set(map(tuple,suffix))) and all(suffix)
    for name,x in zip(names,suffix,strict=True):
        assert tok.decode(x,clean_up_tokenization_spaces=False)==name
    # Count the three canonical starts, comprising every valid training form here.
    starts=(' {',' {}',' {"')
    edges=tok(list(starts),add_special_tokens=False).input_ids
    assert all(len(h)==1 for h in edges)
    edges=[p[0]for p in edges]
    assert len(set(edges))==3
    for text in [' {}',' {"x":"a"}']:
        valid=tok([v+text for v in names],add_special_tokens=False).input_ids
        assert all(y[:len(x)]==x and y[len(x)]in edges for x,y in zip(suffix,valid,strict=True))
    for a,b in itertools.permutations(suffix,2):
        if a==b[:len(a)]:assert b[len(a)]not in edges
    trainer,n,total=src.spec(ds,o)
    if ds=='ste':
        hist=trainer.src.state(n-1)[1];canonical=trainer.src.call
    else:
        hist=trainer.src.state(o,n-1)[1];canonical=trainer.src.canonical
    idx=dict(zip(names,suffix,strict=True))
    training=tok([canonical(x)for x in hist],add_special_tokens=False).input_ids
    support=collections.Counter()
    for x,y in zip(hist,training,strict=True):
        label=idx[src.method(ds,x)]
        assert y[:len(label)]==label and y[len(label)]in edges
        support[y[len(label)]]+=1
    assert sum(support.values())==(1200 if ds=='ste'else 400)
    msgs=[gen.chat(tok,v)for v in texts]
    assert len(msgs)==len(keys)
    seq=tok(msgs,add_special_tokens=False).input_ids
    width=sum(map(len,suffix))
    length=collections.Counter(len(z)for z in seq)
    assert max(length)+width<3990
    assert min(length)>1
    fees=[]
    for (view,part),rows in itertools.groupby(range(len(keys)),key=lambda j:keys[j][:2]):
        q=[len(seq[j])for j in rows];size=len(q)
        fees.append(dict(view=view,part=part,n=size,queries=sum(q),names=len(names)*size,
            suffix=width*size,logical=len(names)*sum(q)+width*size,packed=sum(q)+width*size,
            squares=sum((x+width)**2 for x in q)))
    # Compute only a local checksum of public prompts for the unchanged full and omitted displays.
    prompts={v:hx({hx(x):x for x,(view,part,k)in zip(texts,keys,strict=True)if part=='probe'and v==view})for v in ['full','none']}
    meta=dict(names=names,ages=ages,edges=edges,lengths=list(map(len,suffix)),
        support={str(e):support[e]for e in edges},max=max(length)+width,tokens=hx(seq),
        keys=hx(keys),suffix=hx(suffix),text=hx(texts),prompts=prompts,fees=fees,views=list(roster),n=len(seq))
    return seq,suffix,keys,meta
def run(m,ds,orders):
    tok=panel.FixedSize(t.tokenizer(m))
    for o in orders:
        sig=stamp(m,ds,o);q,p,k,z=build(tok,ds,o)
        prev=load(src.loc(m,ds,o))
        assert z['prompts']==prev['material']['reference']
        assert all(reader.config(m,ds,o,v)['source']==prev['reference'][v]for v in 'AMN')
        tok.check()
        target=info(m,ds,o)
        target.parent.mkdir(exist_ok=True,parents=True)
        assert not target.exists()and sig==stamp(m,ds,o)
        print('material',m,ds,o,z['n'],len(p),z['max'],z['support'],
          sum(x['packed']for x in z['fees']),sum(x['logical']for x in z['fees']),
          put(target,dict(job=os.environ['SLURM_JOB_ID'],sig=sig,meta=z)),flush=True)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

