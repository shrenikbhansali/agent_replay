"""Verify generation and commit an answer using only the first of 32 worlds."""
from gen466 import ROOT,OUT,DOC,sha,read,load,SEEDS,name,params,jobs,files,priorinfo
from board466 import tok
from world465 import EVAL,make_db,world,write
from exercisecheck import records
from grade461 import unpack,validate,layout,vcalc,enumerated
from seal461 import rule
from draftexec import bounded,fixed,stored_objects,solve,selftest
from pathlib import Path
from collections import Counter
import sys,os
def paths():
    sources=files()+[DOC,Path(__file__)]+[ROOT/'src'/(f+'.py')for f in ('schema_load','sql_guard','draftexec','exercisecheck','draftcheck','seal461','grade461')]
    return {p.name:sha(p)for p in sources}
def path(m):return OUT/m/'seal.json'
def check(d,doc,tr):
    raw=read(d/'args.json');a=params(*(raw[k]for k in ('m','v','k','job')))
    z=read(d/'complete.json');env=read(d/'environment.json')
    assert vars(a)==raw and name(a)+'_'+z['job']==d.name
    assert env['model']==read(ROOT/'env'/(a.m+'.json'))and env['seed']==a.k and env['rank']==8 and env['target']=='full'
    assert z['proof']==priorinfo(a,replay=True)[1]and z['inputs']==sha(DOC)
    pins=read(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in files()}and all(sha(d/'code'/key)==sig for key,sig in pins.items())
    out={};total=Counter()
    for code,items,streams in jobs(a,doc):
        route=z['routes'][code];file=d/(code+'.jsonl')
        assert route['output']==sha(file)
        body=records(tr,file,items,route['cost'],batch=a.batch,toks=a.budget,limit=a.limit)
        for entry in body.values():entry['top_masked']=0
        out[code]=body
        total.update(route['cost'])
    assert set(out)==set(z['routes'])and not total['top_masked']
    return a,out,dict(parent=d.name,receipt=sha(d/'complete.json'),cost=total,seconds=z['seconds'],peak=z['peak'],gpu=env['gpu'])
def solve_world(d,index,queries):
    db=bounded(make_db(d,world(d,index)));aux=fixed(db)
    y={q:solve(db,q)for q in queries}
    aux.close();db.close();stored_objects.cache_clear()
    return y
def requests(d,doc,gen):
    ids=[u for u in doc['ids']if doc['rows'][u]['db']==d.entity]
    assert len(ids)==90
    q=list(dict.fromkeys(gen[k][u]['sql']for k in gen for u in ids))
    return ids,q
def first(doc,gen):
    result={};n=0
    for d in EVAL:
        ids,queries=requests(d,doc,gen)
        solved=solve_world(d,0,queries)
        for u in ids:
            result[u]={k:solved[c[u]['sql']]for k,c in gen.items()}
        n+=sum(q is not None for q in solved)
    return result,n
def seal(m,jobids):
    assert not path(m).exists()and len(jobids)==len(SEEDS)*2
    root=path(m).parent
    tr=tok(m);doc=load();ids=doc['ids']
    selftest()
    gen={};receipts=[]
    for j in jobids:
        [file]=(ROOT/'runs').glob('meaning466_'+m+'_*_'+j+'/complete.json')
        a,body,cost=check(file.parent,doc,tr)
        assert a.m==m
        receipts.append(cost)
        for code,c in body.items():
            k=enumerated(a.v,a.k,code)
            assert k not in gen and set(c)==set(ids)
            gen[k]=c
        print('verified',cost['parent'],cost['cost']['n'],flush=True)
    keys=sorted(gen);idx={k:i for i,k in enumerate(keys)}
    assert len(keys)==len(SEEDS)*20 and len(ids)==360
    exe,n=first(doc,gen)
    X=unpack(ids,keys,exe,gen)
    arms=layout('O','N');locks={}
    for (k,l),by in arms.items():
        if k!=l:continue
        for z in by.values():
            for rows in z.values():
                for row in rows:
                    key=' '.join(row)
                    assert key not in locks
                    locks[key]=[rule([exe[u][t][1][0] if exe[u][t][1]else None for t in row])for u in ids]
    assert validate(arms,idx,X['fp'],locks)==set(locks)and len(locks)==54
    print('sealed',write(path(m),dict(model=m,source=paths(),receipts=receipts,spent=n,
       data={s:write(root/(s+'.json'),x)for s,x in [('generated',gen),('execution',exe),('policies',locks)]})))
def verify(m):
    p=path(m);z=read(p)
    assert z['source']==paths()and z['model']==m
    for r in z['receipts']:assert sha(ROOT/'runs'/r['parent']/'complete.json')==r['receipt']
    assert z['data']=={s:sha(p.parent/(s+'.json'))for s in ('generated','execution','policies')}
    return z
if __name__=='__main__':
    os.umask(0o077)
    seal(sys.argv[1],sys.argv[2:])
