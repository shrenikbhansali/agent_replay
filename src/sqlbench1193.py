"""Build a database-disjoint Spider development screen and independently grade one SQL per request."""
import sqlite3,sys,json,os,re,zipfile,tempfile,collections,itertools
from contextlib import closing
from pathlib import Path
from trace499 import ROOT,hx,put
from bxproof import freeze,load,sha
import schema_load as raw
import sql_guard as guard
OUT=ROOT/'results/program/1193'
PLAN=ROOT/'notes/1193_pre.md'
LOCK=ROOT/'results/program/970/census.json'
INP={k:raw.OUT/(k+'_train.json')for k in ('requests','answers','inventory','catalog')}
PUBLIC=OUT/'public.json'
PRIVATE=OUT/'grading.json'
AUDIT=OUT/'index.json'
def pins():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),Path(raw.__file__),Path(guard.__file__),
            ROOT/'src/bxproof.py',ROOT/'src/trace499.py',PLAN,LOCK,*INP.values()]}
def cat(db,meta):
    assert db==meta['db_id']
    names=meta['table_names_original'];cols=meta['column_names_original']
    cv=[[]for _ in names]
    for i,((table,col),typ)in enumerate(zip(cols,meta['column_types'],strict=True)):
        if table<0:continue
        cv[table].append(col+' '+typ+(' PK'if i in meta['primary_keys']else''))
    plain=[name+'('+', '.join(spec)+')'for name,spec in zip(names,cv,strict=True)]
    key=lambda i:names[cols[i][0]]+'.'+cols[i][1]
    joins=[key(a)+' = '+key(b)for a,b in meta['foreign_keys']]
    if joins:plain.append('Foreign keys: '+', '.join(joins))
    return '\n'.join(plain)
def check_source():
    assert sha(LOCK)=='0c69941d0628019e1ffe7633755e8286f5fc9dc288d979f5e99aca8ae5cc8310'
    census=load(LOCK)
    assert sha(raw.SRC)==census['zipsha']=='00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b'
    assert all(sha(f)==census['sources'][str(f.relative_to(ROOT))]for f in INP.values())
    return census
def allocate(census):
    omit={db for db,x in census['report'].items()if x.get('shapes',0)>=24}
    assert len(omit)==51
    dbs=sorted(set(census['report'])-omit,key=lambda d:hx([1193,d]))
    assert len(dbs)==89
    assignment={d:'fit'if i<59 else'probe'for i,d in enumerate(dbs)}
    assert not set(assignment)&omit
    return assignment
def extract_db(archive,db,folder,identity):
    path,digest=raw.extract(archive,db,folder)
    assert digest==identity
    return guard.bounded(raw.connect(path))
def build():
    census=check_source();split=allocate(census)
    unpack={k:load(f)for k,f in INP.items()if k!='catalog'}
    data=[(str(i),d,q)for i,d,q in unpack['requests']if d in split]
    assert len(data)==3068
    normalized=lambda q:' '.join(q.casefold().split())
    hidden={normalized(q)for i,d,q in data if split[d]=='probe'}
    dbhash={x['db']:x['sha']for x in unpack['inventory']if x['db']in split}
    assert len(dbhash)==89
    catalog={};exclude=collections.Counter();goals=[];gold={};checks={}
    with zipfile.ZipFile(raw.SRC)as base:
        metadata={x['db_id']:x for x in json.loads(base.read('spider_data/tables.json'))if x['db_id']in split}
        for d in sorted(split):
            catalog[d]=cat(d,metadata[d])
            with tempfile.TemporaryDirectory()as td,closing(extract_db(base,d,Path(td),dbhash[d]))as db:
                for i,k,q in data:
                    if k!=d:continue
                    if split[d]=='fit'and normalized(q)in hidden:
                        exclude['question_collision']+=1;continue
                    query=unpack['answers'][i]['query'].strip()
                    flag,tabs,rows=guard.run_sql(db,query)
                    if flag!='ok':
                        exclude[split[d]+'_reference_'+flag]+=1;continue
                    ordered=bool(re.search(r'\border\s+by\b',query,re.I))
                    goals.append(dict(id=i,db=d,q=q,pool=split[d]))
                    gold[i]=dict(query=query,empty=not bool(rows),ordered=ordered,n=len(rows))
    assert len(data)==sum(exclude.values())+len(goals)
    assert not {z['db']for z in goals if z['pool']=='fit'}&{z['db']for z in goals if z['pool']=='probe'}
    goals.sort(key=lambda z:hx([1193,z['id'],'order']))
    public=dict(catalog=catalog,goals=goals)
    private=dict(dbhash=dbhash,gold=gold)
    proof={}
    for part in ('fit','probe'):
        subset=[x for x in goals if x['pool']==part]
        proof[part]=dict(db=len(set(x['db']for x in subset)),n=len(subset),
                         empty=sum(gold[x['id']]['empty']for x in subset),
                         ordered=sum(gold[x['id']]['ordered']for x in subset),
                         max_schema=max(len(catalog[x['db']])for x in subset))
    print('scorable',proof,dict(exclude),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    for path,content in [(PUBLIC,public),(PRIVATE,private)]:
        if path.exists():assert load(path)==content
        else:put(path,content)
    summary=dict(sources=pins(),data={p.name:sha(p)for p in (PUBLIC,PRIVATE)},assignment=hx(split),
                 panels=proof,discarded=dict(exclude),zip=census['zipsha'])
    if AUDIT.exists():
        prev=load(AUDIT)
        assert prev.pop('job')!=os.environ['SLURM_JOB_ID']and prev==summary
        freeze(OUT/'checked.json',dict(job=os.environ['SLURM_JOB_ID'],**summary))
    else:freeze(AUDIT,dict(job=os.environ['SLURM_JOB_ID'],**summary))
def inputs():
    rec=load(AUDIT)
    assert rec['sources']==pins()and rec['data'][PUBLIC.name]==sha(PUBLIC)
    return load(PUBLIC)
def secret():
    rec=load(AUDIT)
    assert rec['sources']==pins()and rec['data'][PRIVATE.name]==sha(PRIVATE)
    return load(PRIVATE)
def tolerant(a,b,ordered):
    if b is None or len(a)!=len(b):return False
    if guard.equal(a,b,ordered):return True
    if not a or len(a[0])!=len(b[0]):return False
    # Only columns with compatible marginal values can be a candidate for an exchange.
    def bag(v):return tuple(v)if ordered else collections.Counter(v)
    left=list(map(bag,zip(*a)));right=list(map(bag,zip(*b)))
    options=[[i for i,y in enumerate(right)if x==y]for x in left]
    if not all(options):return False
    for j,p in enumerate(itertools.product(*options)):
        if j>=10000:return False
        if len(set(p))<len(p):continue
        if guard.equal(a,[tuple(row[k]for k in p)for row in b],ordered):return True
    return False
def test():
    a=[(1,3),(2,4),(2,4)];b=[(4,2),(4,2),(3,1)]
    assert tolerant(a,b,False)and not tolerant(a,b,True)and not tolerant(a,b[1:],False)
    assert not tolerant([(1,2),(3,4)],[(1,4),(3,2)],False)
    assert tolerant([],[],False)and not tolerant([],None,False)
    assert tolerant([(1,2)],[(2,1)],True)
    assert not tolerant([(1,2)],[(1,)],False)
def grade(goals,outputs):
    """Run locally on CPU only. No raw database results leave the connection."""
    test()
    known=inputs()['goals']
    assert [z for z in known if z['pool']in {x['pool']for x in goals}]==goals
    private=secret()
    assert sha(raw.SRC)==load(AUDIT)['zip']
    assert len(goals)==len(outputs)
    result=[None]*len(goals)
    by=collections.defaultdict(list)
    for i,x in enumerate(goals):by[x['db']].append(i)
    with zipfile.ZipFile(raw.SRC)as archive:
        for d,items in sorted(by.items()):
            with tempfile.TemporaryDirectory()as td,closing(extract_db(archive,d,Path(td),private['dbhash'][d]))as db:
                for i in items:
                    ref=private['gold'][goals[i]['id']]
                    state,_,answer=guard.run_sql(db,ref['query'])
                    assert state=='ok'and len(answer)==ref['n']
                    cmd=outputs[i]
                    flag,_,pred=guard.run_sql(db,cmd)if cmd else ('missing',None,None)
                    if flag!='ok':pred=None
                    ordered=ref['ordered']
                    exact=guard.equal(answer,pred,ordered)
                    result[i]=dict(status=flag,valid=flag=='ok',empty=ref['empty'],ordered=ordered,
                              success=exact,tolerant=tolerant(answer,pred,ordered),
                              same=cmd==ref['query'],id=goals[i]['id'])
    return result
if __name__=='__main__':
    os.umask(0o077);test();build()
