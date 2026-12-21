"""Extract only named Spider train databases. Separate requests, observed catalog and evaluator metadata."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,hashlib,zipfile,json,re,sqlite3,os,tempfile
from skill_nouns import ROOT,DST

DATA=ROOT/'external/cl-data/spider'
OUT=DST/'spider'
SRC=DATA/'spider_data.zip'
def dbpath(db):
    assert re.fullmatch('[a-zA-Z0-9_]+',db)
    return 'spider_data/database/'+db+'/'+db+'.sqlite'
def digest(s):return hashlib.sha256(s).hexdigest()
def htxt(t):return digest(t.encode())
def normalize(x):return ' '.join(x.lower().strip().split())
def extract(f,db,path):
    label=dbpath(db)
    assert f.getinfo(label).file_size<400*1024**2
    raw=f.read(label)
    assert raw.startswith(b'SQLite format 3\0')
    dest=path/(db+'.sqlite')
    with dest.open('xb')as out:out.write(raw)
    return dest,digest(raw)
def connect(path):
    db=sqlite3.connect(path.absolute().as_uri()+'?mode=ro&immutable=1',uri=True)
    db.execute('PRAGMA trusted_schema = OFF')
    db.execute('PRAGMA query_only = ON')
    db.execute('PRAGMA temp_store = MEMORY')
    return db
def capture(conn,sql,execute=False,ticks=2200,limit=25000,deny_sources=None):
    if not re.match(r'\s*(SELECT|WITH)\b',sql,re.I)or len(sql)>12000:
        raise ValueError('expected SELECT')
    budget=ticks
    def progress():
        nonlocal budget
        budget-=1
        return int(budget<=0)
    seen=set()
    def allow(kind,x,y,dbname,trigger):
        if trigger is not None and (deny_sources is None or trigger.lower()in deny_sources):
            return sqlite3.SQLITE_DENY
        if kind==sqlite3.SQLITE_READ:
            if dbname not in (None,'main') or not x or str(x).lower().startswith('sqlite_'):
                return sqlite3.SQLITE_DENY
            seen.add(str(x).lower())
            return sqlite3.SQLITE_OK
        if kind==sqlite3.SQLITE_SELECT:return sqlite3.SQLITE_OK
        if kind==sqlite3.SQLITE_FUNCTION and str(y).lower()in {
            'count','min','max','sum','avg','total','like','glob','cast','nullif','ifnull','coalesce','round','lower','upper','abs',
            'substr','substring','length','instr','trim','ltrim','rtrim','date','datetime','julianday','strftime','time',
            'replace','char','typeof','group_concat','rank','dense_rank','row_number','lag','lead'}:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    try:
        conn.set_progress_handler(progress,1000)
        conn.set_authorizer(allow)
        # EXPLAIN validates the query and captures the underlying base tables, with no row execution.
        cur=conn.execute((''if execute else 'EXPLAIN ')+sql)
        out=None
        if execute:
            out=cur.fetchmany(limit+1)
            if len(out)>limit:raise ValueError('too many rows')
        cur.close()
        return sorted(seen),out
    finally:
        conn.set_authorizer(None)
        conn.set_progress_handler(None,0)
def get_train():
    sys.path.append(str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    path=DATA/'train-00000-of-00001.parquet'
    assert digest(path.read_bytes())=='cb4b681558f6f8f428e516fb94c5a1cb19c5a0a0c153c0618c8cc4a28115d4cb'
    return pq.read_table(path,columns=['db_id','question','query']).to_pylist()
def docwrite(f,o):
    s=json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n'
    if f.exists():assert f.read_text()==s
    else:f.write_text(s)
    return htxt(s)
def package():
    OUT.mkdir(exist_ok=True)
    q=get_train()
    byid=defaultdict(list)
    for i,r in enumerate(q):byid[r['db_id']].append(i)
    print('input',len(q),len(byid),flush=True)
    assert digest(SRC.read_bytes())=='00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b'
    catalogs={}; requests=[]; answers={};records=[]
    counts=Counter()
    with zipfile.ZipFile(SRC)as z,tempfile.TemporaryDirectory()as tmp:
        schemas={r['db_id']:r for r in json.loads(z.read('spider_data/tables.json'))if r['db_id']in byid}
        assert byid.keys()==schemas.keys()
        for db in sorted(byid):
            d=schemas[db]
            file,sha=extract(z,db,Path(tmp))
            conn=connect(file)
            t=[normalize(x) for x in d['table_names']]
            originals=d['table_names_original']
            tableids={x.lower():j for j,x in enumerate(originals)}
            assert len(tableids)==len(t)
            fields=[[]for _ in t];original_cols=[[]for _ in t]
            for (i,col),(k,raw),type0 in zip(d['column_names'],d['column_names_original'],d['column_types']):
                assert i==k
                if i==-1:continue
                fields[i].append(normalize(col))
                original_cols[i].append([raw,type0])
            obs=0
            for a in range(len(t)):
                actual=[v[0].lower().strip()for v in conn.execute('SELECT name FROM pragma_table_info(?) ORDER BY cid',(originals[a],))]
                metadata=[v[0].lower().strip()for v in original_cols[a]]
                obs+=int(actual!=metadata)
            issues=[];qcnt=0
            for i in byid[db]:
                ans=q[i]['query']
                requests.append([i,db,q[i]['question']])
                try:
                    names,_=capture(conn,ans)
                    jj=sorted(tableids[v]for v in names)
                    if not jj:raise ValueError('no tables read')
                    qcnt+=1
                except (sqlite3.Error,ValueError,KeyError)as ex:
                    issues.append([i,str(ex)[:178]])
                    jj=[]
                answers[i]=dict(query=ans,relations=jj)
            conn.close()
            catalog=dict(names=t,originals=originals,fields=fields,columns=original_cols)
            catalogs[db]=catalog
            goals=sorted(set().union(*map(set,fields)))
            records.append(dict(db=db,sha=sha,n=len(t),columns=sum(map(len,fields)),goals=len(goals),mismatch=obs,
                 requests=len(byid[db]),usable=qcnt,issues=issues))
            counts.update(schemas=1,request=len(byid[db]),ok=qcnt,fields=len(goals),tables=len(t),mismatch=obs)
            file.unlink()
    requests.sort()
    assert [i for i,*_ in requests]==list(range(len(q)))
    print('total',counts,flush=True)
    print('tables',Counter(v['n']for v in records))
    print('bad schema',[(v['db'],v['mismatch'])for v in records if v['mismatch']])
    print('issues',[v['issues'][0]for v in records if v['issues']][:5])
    print('eligible 3+, 4+, 5+',*[sum(1 for v in records if v['n']>=j and v['mismatch']==0)for j in [3,4,5]])
    for name,obj in [('catalog',catalogs),('requests',requests),('answers',answers),('inventory',records)]:
        print(name,docwrite(OUT/(name+'_train.json'),obj))
if __name__=='__main__':package()
