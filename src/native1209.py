"""Outcome-blind public requests and a private, read-only evaluator for two released splits."""
from pathlib import Path
import contextlib,collections,functools,sys,os,json,re,sqlite3,shutil,zipfile,tempfile
from bxproof import ROOT,load,sha,freeze
from trace499 import hx,norm
import sqlbench1193 as s
from sqlbench1193 import raw,guard
import sqlbank1194 as bank
import amend1209 as amended
OUT=ROOT/'results/program/1209'
REG=OUT/'amended.json'
PLAN=ROOT/'notes/1209_pre.md'
PUBLIC=OUT/'public.json'
PRIVATE=OUT/'gold.json'
INDEX=OUT/'enrollment.json'
PROOF=OUT/'verified.json'
ASSETS=ROOT/'external/cl-data/bird1209'
ARCHIVE=ASSETS/'dev.zip'
RELEASE=ASSETS/'dev_20251106.json'
INPUTS={raw.SRC:'00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b',
        ARCHIVE:'cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630',
        RELEASE:'ffd8018378ddb1a8794753e0a31cfc81862ff7318a5184c22f3dc4ce03a03feb'}
N={'spider':1034,'bird':1534}
D={'spider':20,'bird':11}
MAX_SQL_STEPS=200_000_000
ROW_CAP=250000
MAX_CELLS=1200000
MAX_TEXT=32000000
def localpath(f):return str(f.relative_to(ROOT))
def sources():
    files=(Path(__file__),PLAN,Path(bank.__file__),Path(s.__file__),Path(raw.__file__),Path(guard.__file__),
           ROOT/'src/trace499.py',ROOT/'src/bxproof.py',bank.INDEX)
    return {**amended.evidence(),**{localpath(p):sha(p)for p in files}}
def gate():
    r=load(REG);assert r['sizes']==N and r['dbs']==D
    assert r['inputs']=={localpath(p):v for p,v in INPUTS.items()}
    assert all(r['sources'][k]==v for k,v in sources().items())
    return r
def cpu():
    assert not os.environ.get('SLURM_JOB_GPUS')
def checkfiles():
    for k,v in INPUTS.items():assert sha(k)==v
@contextlib.contextmanager
def archive(corpus):
    cpu();gate()
    if corpus=='spider':
        assert sha(raw.SRC)==INPUTS[raw.SRC]
        with zipfile.ZipFile(raw.SRC)as z:yield z
    else:
        assert corpus=='bird'and sha(ARCHIVE)==INPUTS[ARCHIVE]
        with zipfile.ZipFile(ARCHIVE)as src,tempfile.TemporaryDirectory()as directory:
            file=Path(directory)/'dev_databases.zip'
            with src.open('dev_20240627/dev_databases.zip')as data,file.open('xb')as f:
                shutil.copyfileobj(data,f,1<<20)
            assert file.stat().st_size==345997266
            with zipfile.ZipFile(file)as z:yield z
@contextlib.contextmanager
def connect(z,corpus,key):
    assert re.fullmatch('[a-zA-Z0-9_]+',key)
    paths=[raw.dbpath(key)]if corpus=='spider'else [n for n in z.namelist()
         if n.endswith('/'+key+'/'+key+'.sqlite')and '__MACOSX'not in n and '..'not in n]
    path,=paths
    assert 0<z.getinfo(path).file_size<=5*(1<<30)
    with tempfile.TemporaryDirectory()as folder:
        dbpath=Path(folder)/'source.sqlite'
        with z.open(path)as source,dbpath.open('xb')as dest:
            shutil.copyfileobj(source,dest,1<<20)
        fingerprint=sha(dbpath)
        with contextlib.closing(guard.bounded(raw.connect(dbpath)))as db:
            db.text_factory=lambda t:t.decode('utf8','replace')
            if hasattr(db,'setlimit'):db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN,1024)
            db.execute('PRAGMA cache_size = -131072')
            yield db,fingerprint
        assert sha(dbpath)==fingerprint
def catalog(db):
    def quote(name):return '"'+name.replace('"','""')+'"'
    names=[k for k, in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
           if not k.lower().startswith('sqlite_')]
    out=[];fks=[]
    for table in names:
        cols=list(db.execute('PRAGMA table_info('+quote(table)+')'))
        assert cols
        out.append(table+'('+', '.join(str(c[1])+' '+str(c[2])+(' PK'if c[5]else'')for c in cols)+')')
        for row in db.execute('PRAGMA foreign_key_list('+quote(table)+')'):
            fks.append(table+'.'+str(row[3])+' = '+str(row[2])+'.'+str(row[4]))
    assert out
    if fks:out.append('Foreign keys: '+', '.join(fks))
    return '\n'.join(out)
FUNCTIONS=set('count min max sum avg total like glob cast nullif ifnull coalesce round lower upper abs substr substring length instr trim ltrim rtrim date datetime strftime time julianday replace char typeof group_concat rank dense_rank row_number lag lead first_value last_value percent_rank concat iif unicode hex floor ceil ceiling sqrt pow power mod log ln exp sign json_extract'.split())
def execute(db,sql):
    """Only a read-only SELECT on the named database may produce an answer."""
    if not sql:return 'missing',None
    if len(sql)>12000 or not re.match(r'\s*(?:select|with)\b',sql,re.I):return 'invalid',None
    stored=guard.stored_objects(db)
    tables=set()
    def allow(action,x,y,base,via):
        if via and via.lower()in stored:return sqlite3.SQLITE_DENY
        if action==sqlite3.SQLITE_SELECT:return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_READ and base in (None,'main')and x and not x.lower().startswith('sqlite_'):
            tables.add(x);return sqlite3.SQLITE_OK
        if action==sqlite3.SQLITE_FUNCTION and (y or '').lower()in FUNCTIONS:return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    budget=MAX_SQL_STEPS//10000
    def stop():
        nonlocal budget
        budget-=1
        return int(budget<0)
    try:
        db.set_authorizer(allow);db.set_progress_handler(stop,10000)
        cur=db.execute(sql)
        if not tables:return 'constant',None
        values=[];size=0
        for row in cur:
            values.append(row)
            size+=sum(len(x)for x in row if isinstance(x,(str,bytes)))
            if len(values)>ROW_CAP or len(values)*len(row)>MAX_CELLS or size>MAX_TEXT:return 'limit',None
        return 'ok',values
    except (sqlite3.Error,sqlite3.Warning,ValueError,UnicodeError,OverflowError)as exc:
        return ('limit'if 'interrupt'in str(exc).lower()else'invalid'),None
    finally:
        db.set_progress_handler(None,0);db.set_authorizer(None)
def compare(corpus,gflag,gold,pflag,pred,ordered):
    valid=gflag==pflag=='ok'
    strict=valid and guard.equal(gold,pred,ordered)
    tolerant=valid and s.tolerant(gold,pred,ordered)
    bag=valid and guard.equal(gold,pred,False)
    sets=valid and set(gold)==set(pred)
    return dict(success=tolerant if corpus=='spider'else sets,strict=strict,tolerant=tolerant,bag=bag,sets=sets,
                valid=pflag=='ok',status=pflag,scorable=gflag=='ok',empty=gold==[],order=ordered)
def contents(corpus):
    gate();cpu()
    if corpus=='spider':
        with archive(corpus)as z:
            rawdata=json.loads(z.read('spider_data/dev.json'))
            wanted={r['db_id']for r in rawdata}
            tables={v['db_id']:s.cat(v['db_id'],v)for v in json.loads(z.read('spider_data/tables.json'))if v['db_id']in wanted}
    else:
        assert sha(RELEASE)==INPUTS[RELEASE]
        text=RELEASE.read_text(encoding='utf-8-sig').strip()
        rawdata=json.loads(text)if text[0]=='['else[json.loads(line)for line in text.splitlines()if line.strip()]
        tables={}
    assert len(rawdata)==N[corpus],(corpus,len(rawdata))
    public=[];private={}
    for i,row in enumerate(rawdata):
        key=corpus+'_'+str(i).zfill(4);db=row['db_id']
        q=row['question'].strip()
        if corpus=='bird'and (row['evidence']or'').strip():q+='\nEvidence\n'+row['evidence'].strip()
        query=row['query'if corpus=='spider'else'SQL'].strip()
        assert q and query
        public.append(dict(id=key,db=db,q=q))
        private[key]=dict(query=query,ordered=bool(re.search(r'\border\s+by\b',query,re.I)),
             index=row.get('question_id',i),original=hx(norm(row['question'])))
    assert len(set(v['db']for v in public))==D[corpus]
    return public,private,tables
def groups(goals):
    obj=collections.defaultdict(list)
    for i,row in enumerate(goals):obj[row['db']].append(i)
    return sorted(obj.items())
def prepare():
    cpu();s.test();checkfiles();gate()
    train=amended.resources()
    fitted=[train[1][v['id']]for v in train[4]['both']]
    assert len(fitted)==768
    qtrain={hx(norm(x['q']))for x in fitted}
    dbtrain={x['db']for x in fitted}
    public={};private={};summary={}
    for corpus in N:
        requests,answers,tables=contents(corpus)
        assert not dbtrain.intersection(k['db']for k in requests)
        hashes={};counts=collections.Counter()
        with archive(corpus)as z:
            for dbname,indices in groups(requests):
                with connect(z,corpus,dbname)as (db,sig):
                    hashes[dbname]=sig
                    if corpus=='bird':tables[dbname]=catalog(db)
                    assert tables[dbname]
                    for i in indices:
                        key=requests[i]['id'];case=answers[key]
                        status,res=execute(db,case['query'])
                        case.update(status=status,n=len(res)if res is not None else None,empty=res==[])
                        counts[status]+=1
                    print(corpus,len(hashes),len(indices),dict(counts),flush=True)
        assert set(hashes)==set(tables) and len(tables)==D[corpus]
        public[corpus]=dict(goals=requests,catalog=tables)
        private[corpus]=dict(answers=answers,hashes=hashes)
        summary[corpus]=dict(n=len(requests),databases=len(tables),training_collision=sum(
            row['original']in qtrain for row in answers.values()),references=dict(counts),
            empty=sum(x['empty']for x in answers.values()),ordered=sum(x['ordered']for x in answers.values()))
    for path,data in ((PUBLIC,public),(PRIVATE,private)):
        if path.exists():assert load(path)==data
        else:freeze(path,data)
    card=dict(summary=summary,registered=sha(REG),public=sha(PUBLIC),private=sha(PRIVATE),sources=sources(),
              sqlite=sqlite3.sqlite_version)
    job=os.environ['SLURM_JOB_ID']
    if INDEX.exists():
        first=load(INDEX)
        assert first.pop('job')!=job and first==card
        freeze(PROOF,dict(card,job=job,receipt=sha(INDEX)))
    else:freeze(INDEX,dict(card,job=job))
def public(corpus):
    gate();idx=load(PROOF)
    assert idx['registered']==sha(REG)and idx['receipt']==sha(INDEX)
    assert sha(PUBLIC)==idx['public']and sources()==idx['sources']
    return load(PUBLIC)[corpus]
def grade(corpus,texts):
    cpu();goals=public(corpus)['goals']
    idx=load(PROOF);assert idx['private']==sha(PRIVATE)and idx['sqlite']==sqlite3.sqlite_version
    assert all(len(v)==len(goals)for v in texts.values())
    secret=load(PRIVATE)[corpus]
    raw={k:[None]*len(goals)for k in texts}
    with archive(corpus)as z:
        for d,indices in groups(goals):
            with connect(z,corpus,d)as (db,sig):
                assert sig==secret['hashes'][d]
                for i in indices:
                    key=goals[i]['id'];ref=secret['answers'][key]
                    state,ans=execute(db,ref['query'])
                    assert state==ref['status']and (len(ans)if ans is not None else None)==ref['n']
                    cache={}
                    for name,series in texts.items():
                        cmd=series[i]
                        if cmd not in cache:
                            status,out=execute(db,cmd)
                            cache[cmd]=compare(corpus,state,ans,status,out,ref['ordered'])
                        raw[name][i]=dict(cache[cmd],id=key)
            print('graded',corpus,len(indices),indices[-1],flush=True)
    return raw
def test():
    s.test();guard.test()
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'x.db'
        with contextlib.closing(sqlite3.connect(path))as db:
            db.execute('create table things (i int, name text)')
            db.executemany('insert into things values (?,?)',[(1,'milk'),(1,'milk'),(2,'water')])
            db.commit()
        with contextlib.closing(guard.bounded(raw.connect(path)))as db:
            assert 'things(i INT, name TEXT)'in catalog(db)
            flag,result=execute(db,'SELECT i, name FROM things')
            assert flag=='ok'and len(result)==3
            for q in ['SELECT 7','SELECT * FROM sqlite_master','DROP TABLE things','SELECT fake() FROM things',
                      'SELECT 1 FROM things; SELECT * FROM things','SELECT * FROM things LIMIT -1; DROP TABLE things']:
                assert execute(db,q)[1]is None
            assert execute(db,'SELECT i, name FROM things')[1]==result
            a=compare('bird','ok',result,'ok',list(set(result)),False)
            assert a['success']and not a['strict']
            b=compare('spider','ok',result,'ok',[(y,x)for x,y in result],True)
            assert b['success']and not b['strict']
            assert not compare('spider','invalid',None,'ok',[],False)['success']
    print('verified local SQLite operations and both comparison rules')
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='prepare':prepare()
    else:raise ValueError(sys.argv[1])
