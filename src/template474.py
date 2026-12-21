"""Template controls for archived adapters. All pre-grading transforms use only visible fields."""
from board469 import load,sha,read,write,ROOT,DOC,tok,prior,SEEDS,h
from gen469 import files as originals
from types import SimpleNamespace as NS
from pathlib import Path
from collections import Counter
import os,sys,re
DEST=ROOT/'results/program/474'
CODES='PTIKN'
COND=' If a named procedure is not defined in this question, infer its exact conditions and thresholds from the solved examples. If this question states conditions explicitly, use the stated conditions even if the examples differ.'
def transform(p):
    front,body=p.split('\n\nCurrent task:\n')
    intro,claims=front.split('\n',1)
    ex=claims.split('\nQuestion: ')
    assert len(ex)==3 and ex[0].startswith('Question: ')
    ex[0]=ex[0][len('Question: '):]
    fields=[q.split('\nSQL: ')for q in ex]
    assert all(len(v)==2 for v in fields)
    schema,question=body.split('\nQuestion: ')
    assert question.endswith('\nSQL:')
    alt='Prior documentation. Adapt the procedure to the available tables and columns.\n'
    alt+='\n'.join(f'Case {i+1}\nRequest = {x}\nProgram = {y}'for i,(x,y)in enumerate(fields))
    return dict(P=alt+'\n\nNew work\n'+body,
      T=schema+'\n'+front+'\n\nQuestion: '+question,
      I=p.removesuffix('\nSQL:')+COND+'\nSQL:',
      K=intro+'\nQuestion: '+ex[0]+'\n\nCurrent task:\n'+body,
      N=body)
def board():
    z=load()
    g={};index={c:{}for c in CODES}
    for u in z['ids']:
        p=z['rows'][u]['prompt']
        qs=transform(p)
        assert len(set(qs.values())|{p})==len(qs)+1
        for c,q in qs.items():
            b=h('474|'+q)
            assert g.setdefault(b,q)==q
            index[c][u]=b
    counts={v:len(set(w.values()))for v,w in index.items()}
    assert all(counts[c]==960 for c in 'PTIK') and counts['N']==244,counts
    assert len(g)==sum(counts.values())
    return sorted(g.items()),index
def files():
    return originals()+[Path(__file__),ROOT/'notes/474_pre.md',DOC]
def params(v,k):
    k=int(k)
    assert v in ('D','M')and k in SEEDS
    return NS(v=v,k=k,s='7',batch=48,budget=24576,limit=160)
def name(a):return f'template474_{a.v}_{a.k}'
def prepare():
    from sql_write import pack
    tr=tok('olmo7')
    data,idx=board()
    packed=pack(data,tr,3936)
    lens={u:len(q)for u,q in packed}
    for c,t in idx.items():print(c,len(set(t.values())),sum(lens[v]for v in t.values())/len(t),max(lens[v]for v in t.values()))
    print('checked',len(data))
def run(*argv):
    import torch
    from lmcore import make_run,meta,now
    from schoollm import decode,loadweights
    from skill_prior import get_reader
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    t=now();a=params(*argv);data,idx=board()
    d=make_run(name(a),a,files())
    r=get_reader('olmo7',a.k,d,lr=1e-4)
    p,z=prior(a.s,a.v,a.k)
    loadweights(r,p/'adapter.safetensors')
    y=d/'out.jsonl';cost=decode(r,data,y,a.batch,a.budget,a.limit)
    receipt=dict(job=os.environ['SLURM_JOB_ID'],adapter=z['adapter'],proof=sha(p/'complete.json'),output=sha(y),
        wall=now()-t,peak=torch.cuda.max_memory_allocated()/2**20,cost=cost)
    meta(d/'complete.json',receipt)
    print('done',receipt)
def paths():
    return {p.name:sha(p)for p in files()+[ROOT/'src/exercisecheck.py',ROOT/'src/draftcheck.py']}
def seal(jobs):
    from exercisecheck import verify_model,records
    from seal469 import verify,dest
    assert len(set(jobs))==len(jobs)==6
    gen={};tr=tok('olmo7')
    expected,idx=board();proofs=[]
    old=verify('7')
    for job in jobs:
        [f]=(ROOT/'runs').glob('template474_*_'+job+'/complete.json')
        d=f.parent;q=read(d/'args.json');r=read(f)
        a=params(q['v'],q['k'])
        assert vars(a)==q and d.name==name(a)+'_'+job and r['job']==job
        verify_model(tr,'7',d,a.k)
        p,z=prior(a.s,a.v,a.k)
        assert r['proof']==sha(p/'complete.json')and r['adapter']==z['adapter']
        pins=read(d/'hashes.json')
        assert pins=={x.name:sha(x)for x in files()}and all(sha(d/'code'/s)==v for s,v in pins.items())
        y=d/'out.jsonl';assert r['output']==sha(y)
        out=records(tr,y,expected,r['cost'],a.batch,a.budget,a.limit)
        key=a.v+str(a.k)
        assert 'O'+key not in gen
        gen['O'+key]=old[key]
        for c in CODES:gen[c+key]={u:out[v]for u,v in idx[c].items()}
        proofs.append(dict(source=d.name,sha=sha(f),cost=r['cost']))
    assert len(gen)==36
    print('sealed',write(DEST/'seal.json',dict(files=paths(),proofs=proofs,old=sha(dest('7')/'seal.json'),
              responses=write(DEST/'responses.json',gen))))
def grade():
    from eval473 import finish
    lock=DEST/'seal.json';z=read(lock)
    assert z['files']==paths()and z['responses']==sha(DEST/'responses.json')
    assert all(sha(ROOT/'runs'/q['source']/'complete.json')==q['sha']for q in z['proofs'])
    gen=read(DEST/'responses.json')
    arms={k:k[:2]for k in gen}
    pairs=[(c+'M',c+'D') for c in 'O'+CODES]+[(c+v,'O'+v)for c in CODES for v in 'DM']
    finish(DEST,gen,arms,pairs,lock)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='seal':seal(sys.argv[2:])
    elif sys.argv[1]=='grade':grade()
    else:run(*sys.argv[1:])
