"""343. SQLite compatibility of the official DB references. No model scoring or exports of solutions."""
from bench343 import data,path
from shop_world import ROOT,sha,write
from schema_load import capture
from sql_guard import bounded
from collections import Counter
from ast import literal_eval
import math,sqlite3,re,sys
OUT=ROOT/'results'/'skills'/'lab'
def quote(s):
    assert isinstance(s,str)and 0<len(s)<256 and '\0'not in s
    return '"'+s.replace('"','""')+'"'
def database(table):
    db=bounded(sqlite3.connect(':memory:',cached_statements=0))
    columns=table['column_info_list'];name=quote(table['name'])
    assert all(v['type']in ('INT','TEXT')for v in columns)
    ddl=', '.join(quote(x['name'])+' '+x['type']for x in columns)
    db.execute('CREATE TABLE '+name+' ('+ddl+')')
    rows=table['row_list']
    assert all(len(row)==len(columns)for row in rows)
    db.executemany('INSERT INTO '+name+' VALUES ('+','.join('?'for x in columns)+')',rows)
    db.commit()
    db.execute('PRAGMA trusted_schema=OFF')
    db.execute('PRAGMA query_only=ON')
    db.execute('PRAGMA temp_store=MEMORY')
    assert db.execute('PRAGMA query_only').fetchone()==(1,)
    return db
def eq(a,b):
    if type(a)in (int,float)and type(b)in(int,float):
        return math.isclose(a,b,rel_tol=1.e-6,abs_tol=1.e-6)
    return a==b
def same(a,b):
    return len(a)==len(b)and all(eq(x,y)for x,y in zip(a,b))
def equal(ref,pred,ordered):
    if ref is None or pred is None or len(ref)!=len(pred):return False
    if all(same(x,y)for x,y in zip(ref,pred)):return True
    if ordered:return False
    matches=[[]for _ in ref]
    for i,x in enumerate(ref):
        matches[i]=[j for j,y in enumerate(pred)if same(x,y)]
        if not matches[i]:return False
    # Bipartite matching preserves multiplicities despite tolerance near floating boundaries.
    owner={}
    def cover(i,used):
        for j in matches[i]:
            if j in used:continue
            used.add(j)
            if j not in owner or cover(owner[j],used):
                owner[j]=i
                return True
        return False
    return all(cover(i,set())for i in range(len(ref)))
def execute(db,sql):
    try:
        names,rows=capture(db,sql,True,limit=500,deny_sources=frozenset())
        return ('ok',rows) if names else ('constant',None)
    except (ValueError,OverflowError,sqlite3.Error,sqlite3.Warning,UnicodeError)as e:
        return type(e).__name__,None
def stream():
    for row in data('db_bench'):
        ans=literal_eval(row['answer_info'])
        if ans['sql'].strip().split()[0].lower()!='select':continue
        yield row['sample_index'],literal_eval(row['table_info']),row['instruction'],ans
def survey():
    modes=Counter();validity=Counter();counts=Counter()
    audit=[]
    for k,table,_,ans in stream():
        db=database(table)
        sql=ans['sql'];gold=ans['direct']
        assert gold is not None
        ordered=bool(re.search(r'\border\s+by\b',sql,re.I))
        status,rows=execute(db,sql)
        db.close()
        exact=equal(gold,rows,True);free=equal(gold,rows,False)
        fit=exact if ordered else free
        assert not exact or free
        modes[status]+=1
        validity[ordered,exact,free]+=1
        counts.update(total=1,strict=int(exact),unordered=int(free),natural=int(fit),sorted=int(ordered))
        audit.append(dict(key=k,ordered=ordered,status=status,exact=exact,free=free,natural=fit))
    assert counts['total']==350 and len({x['key']for x in audit})==350
    out=OUT/'reference343.json'
    assert not out.exists()
    print('source',sha(path('db_bench')),flush=True)
    print('checks',counts,modes,validity,flush=True)
    print('sealed',write(out,dict(script=sha(ROOT/'src'/'labcheck.py'),source=sha(path('db_bench')),counts=counts,audit=audit)))
if __name__=='__main__':survey()
