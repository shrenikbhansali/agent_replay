"""349. Separate public procedure observations from private reward data."""
from draftcheck import choices,codes
from drafts import ROOT,HOME,OUT,SRC,read,write,sha,public,hashed
from sql_guard import test,connect,extract,bounded,run_sql,stored_objects
from pathlib import Path
import sys,sqlite3,collections,tempfile,zipfile,json,math,re
def paths():
    return [ROOT/'src'/t for t in ('sql_guard.py','draftexec.py','schema_load.py')]+[
         ROOT/'notes'/'349_execute_pre.md',OUT/'inventory_train.json',HOME/'manifest.json']
def deps(m):
    return {p.name:sha(p)for p in paths()+([OUT/'answers_train.json']if m=='oracle'else codes(m)+[HOME/f'choices{m}.json'])}
def fixed(conn):
    # Keep SQLite date arithmetic, reject dependence on local time or clock including implicit 'now'.
    copy=sqlite3.connect(':memory:')
    def immutable(name):
        def fn(*args):
            if len(args)<(2 if name=='strftime'else 1):raise ValueError('implicit')
            if any(isinstance(x,(bytes,str))and str(x.decode()if isinstance(x,bytes)else x).strip().lower()in
                   {'now','localtime','utc'} for x in args):raise ValueError('clock')
            return copy.execute('SELECT '+name+'('+','.join('?'for x in args)+')',args).fetchone()[0]
        return fn
    for name in ('date','time','strftime','datetime','julianday'):
        conn.create_function(name,-1,immutable(name),deterministic=True)
    return copy
def selftest():
    test()
    with tempfile.TemporaryDirectory()as tmp:
        p=Path(tmp)/'sample.sqlite'
        c=sqlite3.connect(p);c.execute("CREATE TABLE a AS SELECT '2000-04-19' AS dt");c.close()
        c=bounded(connect(p));copy=fixed(c)
        for q in ['CURRENT_DATE','date()','datetime()',"time('NOW')","date('n'||'ow')","strftime('%Y')","strftime('%Y','now')"]:
            assert run_sql(c,'SELECT '+q+' FROM a')[0]!='ok',q
        assert run_sql(c,"SELECT strftime('%Y',dt) FROM a")[2]==[('2000',)]
        copy.close();c.close();stored_objects.cache_clear()
    assert finger([(4,0.0)])==finger([(4.,-0.)])!=finger([('4',0)])
    a=[(1,),(2,),(2,)]
    assert finger(a)[0]!=finger(a[::-1])[0]and finger(a)[1]==finger(a[::-1])[1]!=finger(a[:2])[1]
def canon(x):
    if x is None or isinstance(x,str):return x
    if isinstance(x,bytes):return ['b',x.hex()]
    if isinstance(x,float)and not math.isfinite(x):return ['f',repr(x)]
    return x.as_integer_ratio()
def finger(rows):
    a=[hashed(json.dumps(list(map(canon,r)),separators=(',',':')))for r in rows]
    return [hashed(''.join(a)),hashed(''.join(sorted(a)))]
def solve(c,s):
    if s is None:return ('parse',0,-1,-1),None
    ok,tabs,y=run_sql(c,s)
    if ok!='ok':return (ok,0,-1,-1),None
    return (ok,len(tabs),len(y),len(y[0])if y else 0),finger(y)
def partition(sig):
    return [[next(i for i,x in enumerate(sig)if x and x[j]==v[j])if v else -1
           for v in sig]for j in range(2)]
def collect(m):
    selftest()
    v=public()
    assert sha(SRC)==v['table']
    target=m=='oracle'
    if target:gold=read(OUT/'answers_train.json')
    else:items=choices(m)
    hist=collections.Counter();types=collections.Counter();spent=0
    dbhash={v['db']:v['sha']for v in read(OUT/'inventory_train.json')}
    records=collections.defaultdict(list)
    for u,w in v['work'].items():records[w['db']].append((u,w))
    obs={};priv={}
    with tempfile.TemporaryDirectory()as tmp,zipfile.ZipFile(SRC)as z:
        for no,(db,reqs)in enumerate(sorted(records.items())):
            p,fp=extract(z,db,Path(tmp));assert fp==dbhash[db]
            c=bounded(connect(p));copy=fixed(c)
            for u,w in reqs:
                if target:
                    q=gold[u]['query']
                    tag,out=solve(c,q)
                    hist[tag[0]]+=1
                    which=int(not re.search(r'\border\s+by\b',q,re.I))
                    priv[u]=None if out is None else [which,out[which]]
                    spent+=1
                else:
                    s=[items[k]['sql']for k in w['actions']]
                    cache={q:solve(c,q) for q in dict.fromkeys(s)}
                    spent+=sum(q is not None for q in cache)
                    meta,answers=zip(*(cache[q]for q in s))
                    hist.update(t[0]for t in meta)
                    group=partition(answers)
                    types[tuple(len(set(j)-{-1})for j in group)]+=1
                    obs[u]=dict(meta=meta,group=group)
                    priv[u]=answers
            copy.close();c.close();stored_objects.cache_clear();p.unlink()
            if no%25==24:print('db',m,no+1,len(priv),spent,flush=True)
    assert priv.keys()==v['work'].keys()
    key=deps(m)
    base=dict(files=key,sqlite=sqlite3.sqlite_version,hist=hist,spent=spent)
    names=['oracle']if target else ['obs'+m,'fp_'+m]
    for name in names:
        p=HOME/(name+'.json')
        assert not p.exists()
        print('sealed',name,write(p,dict(**base,items=obs if name.startswith('obs')else priv)))
    print('finished',m,len(priv),hist,types,spent)
def observations(m):
    r=read(HOME/f'obs{m}.json')
    assert r['files']==deps(m)
    return r['items']
if __name__=='__main__':collect(*sys.argv[1:])
