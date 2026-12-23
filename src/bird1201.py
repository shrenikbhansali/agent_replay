"""Strict SQL transfer restricted to the already public Study 462 training cohort."""
import sqlite3,sys,json,os,re,hashlib,collections
from contextlib import closing
from pathlib import Path
import sqlbench1193 as s
from sqlbench1193 import ROOT,sha,load,freeze,hx,guard,raw,put
OUT=ROOT/'results/program/1201'
PRE=ROOT/'notes/1201_pre.md'
OLD=ROOT/'results/program/462'
BASE=ROOT/'external/cl-data/bird462'
PUBLIC=OUT/'public.json'
PRIVATE=OUT/'grading.json'
INDEX=OUT/'index.json'
def sources():
    paths=[Path(__file__),Path(s.__file__),Path(guard.__file__),Path(raw.__file__),PRE,ROOT/'notes/462_catalog.md',
           ROOT/'notes/462_pre.md',ROOT/'src/bxproof.py',ROOT/'src/trace499.py',s.AUDIT,s.PUBLIC]
    paths.extend(OLD/(k+'.json')for k in ('public','download','graded','seal','inputs'))
    return {str(p.relative_to(ROOT)):sha(p)for p in paths}
def published():
    assert load(OLD/'graded.json')['lock']==sha(OLD/'seal.json')
    for name in ('inputs.json','download.json'):
        assert load(OLD/'seal.json')['inputs'][name]==sha(OLD/name)
    permitted=load(OLD/'inputs.json');doc=load(OLD/'public.json')
    assert permitted['sources']['public.json']==sha(OLD/'public.json')
    ids=permitted['ids'];rows=doc['requests']
    assert len(ids)==len(set(ids))==len(rows)==299 and set(ids)==set(rows)==set(permitted['rows'])
    dbs=sorted(set(z['db']for z in rows.values()))
    assert len(dbs)==19 and all(not doc['stats'][d]['exclude']for d in dbs)
    for k in ids:
        assert all(permitted['rows'][k][n]==v for n,v in rows[k].items())
    return doc,ids,dbs
def norm(q):return ' '.join(re.findall(r'[\w]+',q.lower()))
def key(d,q):return hashlib.sha256(('462|'+d+'|'+norm(q)).encode()).hexdigest()
def gold(rows,pinned):
    path=BASE/'private/train.jsonl';assert pinned[path.name]==sha(path)
    out={}
    # Reuse the 462 reference lookup on exactly the sealed training identifiers.
    with path.open()as f:
        for line in f:
            z=json.loads(line)
            k=key(z['db_id'],z['question'])
            if k not in rows or k in out:continue
            assert rows[k]['db']==z['db_id']and rows[k]['q']==z['question'].strip()
            assert rows[k]['evidence']==(z['evidence']or'').strip()
            out[k]=z['SQL']
    assert set(out)==set(rows)
    return out
def catalog(z):
    lines=[name+'('+', '.join(n+' '+t for n,t in cols)+')'for name,cols in z['tables']]
    joins=[k+' = '+v for k,v in z['fks']]
    return '\n'.join(lines+(['Foreign keys: '+', '.join(joins)]if joins else[]))
def open_db(name,ref):
    path=BASE/'db'/(name+'.sqlite')
    assert path.parent==BASE/'db'and path.is_file()and sha(path)==ref
    return guard.bounded(raw.connect(path))
def grade_one(db,ref):
    state,_,ans=guard.run_sql(db,ref)
    return state,ans
def build():
    assert not os.environ.get('SLURM_JOB_GPUS')
    s.test();lock=sources();doc,ids,dbs=published()
    rows=doc['requests'];pinned=load(OLD/'download.json')['results']
    ref=gold(rows,pinned)
    old={norm(x['q'])for x in s.inputs()['goals']if x['pool']=='fit'}
    dbhash={d:pinned[d+'.sqlite']for d in dbs}
    byid={};private={};reasons=collections.Counter();schemas={}
    for db in dbs:
        schemas[db]=catalog(doc['fields'][db])
        with closing(open_db(db,dbhash[db]))as conn:
            for k in ids:
                x=rows[k]
                if x['db']!=db:continue
                assert key(db,x['q'])==k
                if norm(x['q'])in old:
                    reasons['duplicate']+=1;continue
                state,answer=grade_one(conn,ref[k])
                if state!='ok':
                    reasons['ref_'+state]+=1;continue
                ordered=bool(re.search(r'\border\s+by\b',ref[k],re.I))
                private[k]=dict(query=ref[k],ordered=ordered,n=len(answer),empty=not bool(answer))
                byid[k]=dict(id=k,db=db,pool='probe',q=x['q']+('\nEvidence\n'+x['evidence']if x['evidence']else''))
    goals=[byid[k]for k in ids if k in byid]
    assert len(goals)+sum(reasons.values())==299 and goals
    metadata=dict(n=len(goals),db=len({x['db']for x in goals}),empty=sum(x['empty']for x in private.values()),
                  ordered=sum(x['ordered']for x in private.values()),max_schema=max(map(len,schemas.values())),
                  evidence=sum(bool(rows[x['id']]['evidence'])for x in goals),dropped=dict(reasons))
    print('eligible',metadata,flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    for path,z in [(PUBLIC,dict(catalog=schemas,goals=goals)),(PRIVATE,dict(gold=private,dbhash=dbhash))]:
        if path.exists():assert load(path)==z
        else:put(path,z)
    assert lock==sources()
    protocol=dict(sources=lock,public=sha(PUBLIC),private=sha(PRIVATE),stats=metadata,ordered_ids=hx([x['id']for x in goals]))
    job=os.environ['SLURM_JOB_ID']
    if INDEX.exists():
        rec=load(INDEX)
        assert rec.pop('job')!=job and rec==protocol
        freeze(OUT/'checked.json',dict(protocol,job=job,receipt=sha(INDEX)))
    else:freeze(INDEX,dict(protocol,job=job))
def inputs():
    x=load(INDEX)
    assert x['sources']==sources()and sha(PUBLIC)==x['public']
    z=load(PUBLIC)
    assert x['ordered_ids']==hx([r['id']for r in z['goals']])
    return z
def grades(goals,texts):
    assert not os.environ.get('SLURM_JOB_GPUS')
    assert goals==inputs()['goals']and len(texts)==len(goals)
    assert sha(PRIVATE)==load(INDEX)['private']
    z=load(PRIVATE);out=[None]*len(texts)
    for d in sorted({x['db']for x in goals}):
        with closing(open_db(d,z['dbhash'][d]))as conn:
            for i,x in enumerate(goals):
                if x['db']!=d:continue
                ref=z['gold'][x['id']];cmd=texts[i]
                flag,answer=grade_one(conn,ref['query'])
                assert flag=='ok'and len(answer)==ref['n']
                state,pred=grade_one(conn,cmd)if cmd else('missing',None)
                if state!='ok':pred=None
                ordered=ref['ordered']
                out[i]=dict(status=state,valid=state=='ok',empty=ref['empty'],ordered=ordered,
                          success=guard.equal(answer,pred,ordered),tolerant=s.tolerant(answer,pred,ordered),
                          same=cmd==ref['query'],id=x['id'])
    assert all(out)
    return out
if __name__=='__main__':
    os.umask(0o077);build()
