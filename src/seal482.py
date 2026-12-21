"""Pin all role bindings and all model and translated programs before executing for reward."""
from gen482 import ROOT,OUT,DOC,load,files,tok,check,sha,write,read,SEEDS,Path
from install480 import board,assignments
from board482 import lexical,CODES
from catalog480 import rename
from collections import defaultdict
import sys,os
POLICIES='NHKQOL'
def output(m,stage):
    assert m in ('olmo7','zd') and stage in ('one','all')
    return OUT/m/stage
def pins():
    return {p.name:sha(p)for p in files()+[Path(__file__),ROOT/'src/draftcheck.py',ROOT/'src/exercisecheck.py']}
def convert(cases,z,v,g,inst):
    programs={};bind={}
    assert set(cases)==set(z['pool'])
    for db,i in inst.items():
        src=z['source'][db]
        opts=assignments(i);lex=[lexical(src['options'],q)for q in src['examples']]
        assert lex==src['lexical']and not set(src['ids']).intersection(g[db]['future'])
        mm=[w['translation']for w in lex]
        assert all(x in opts for x in mm)and all(w['delta']=='0'for w in lex)==(mm[0]==mm[1])
        bind[db]=dict(lexical_correct=[int(t==a)for a,t in zip(opts,mm)],tie=mm[0]==mm[1])
        for u in g[db]['future']:
            q={k:cases[a]for k,a in z['index'][u].items()}
            assert set(q)==set(CODES)and u not in programs
            def record(label):
                replies=[q[label+str(j)]for j in range(2)]if label in 'HKQ'else [q['N'if label=='N'else'C']]*2
                sql=[t['sql']for t in replies]
                if label in 'OL':sql=[rename(s,m)if s else None for s,m in zip(sql,opts if label=='O'else mm)]
                return dict(sql=sql,inp=[r['inp']for r in replies],out=[r['out']for r in replies])
            programs[u]={k:record(k)for k in POLICIES}
            assert v['work'][u]['db']==db
    assert set(programs)==set(z['index'])
    return programs,bind
def seal(m,stage,jobs):
    d=output(m,stage);tr=tok(m);z=load();raw=sorted(z['pool'].items())
    v,g,x,inst=board()
    seeds=SEEDS[:1]if stage=='one'else SEEDS
    assert len(jobs)==len(set(jobs))==2*len(seeds)
    gen={};proof=[];agreement=None
    for job in jobs:
        a,c,r=check(job,tr,raw);k=a.v+str(a.k)
        assert k not in gen and a.m==m and a.k in seeds
        gen[k],bind=convert(c,z,v,g,inst)
        if agreement is None:agreement=bind
        assert agreement==bind
        proof.append(r)
        print('locked',k,r['source'],flush=True)
    assert sorted(gen)==sorted(v+str(k)for k in seeds for v in 'DM')
    print('frozen',write(d/'seal.json',dict(files=pins(),proof=proof,results=write(d/'programs.json',gen),
        actors=sorted(gen),binder=agreement,past=x['costs'])))
def locked(m,stage):
    d=output(m,stage);s=read(d/'seal.json')
    assert pins()==s['files']and s['results']==sha(d/'programs.json')
    assert all(sha(ROOT/'runs'/p['source']/'complete.json')==p['digest']for p in s['proof'])
    return s,read(d/'programs.json')
if __name__=='__main__':
    os.umask(0o077);seal(*sys.argv[1:3],sys.argv[3:])
