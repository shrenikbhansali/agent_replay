"""Read-only bounded evaluation. Use a separate CPU job from generation, no remote code."""
from schema_load import capture,connect,extract
from pathlib import Path
import sqlite3,re,tempfile
from collections import Counter
def bounded(conn):
    if hasattr(conn,'setlimit'):
        for attr,b in [('LENGTH',300000),('SQL_LENGTH',13000),('COLUMN',200),('EXPR_DEPTH',120),('VARIABLE_NUMBER',40),
                       ('ATTACHED',0),('FUNCTION_ARG',40),('COMPOUND_SELECT',20),('VDBE_OP',25000),('WORKER_THREADS',0)]:
            conn.setlimit(getattr(sqlite3,'SQLITE_LIMIT_'+attr),b)
    return conn
def stripped(text):
    # Accept a single fenced answer. No editing, picking among samples or correction of table names.
    t=text.strip()
    q=re.fullmatch(r'[\x60]{3}(?:sqlite|sql)?\s*(.*?)\s*[\x60]{3}',t,flags=re.I|re.S)
    if q:t=q.group(1).strip()
    return t
from functools import lru_cache
@lru_cache(maxsize=2)
def stored_objects(conn):
    return frozenset(r[0].lower()for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('view','trigger')"))
def run_sql(conn,sql):
    try:
        # CTEs can populate the final authorizer argument. Block stored views and triggers.
        stored=stored_objects(conn)
        tabs,rows=capture(conn,sql,execute=True,deny_sources=stored)
        if not tabs:return 'constant',tuple(),rows
        return 'ok',tuple(tabs),rows
    except (sqlite3.Error,sqlite3.Warning,OverflowError,ValueError,UnicodeError)as e:
        msg=str(e).lower()
        if 'interrupt'in msg or 'too many rows'in msg:kind='limit'
        elif 'column'in msg:kind='column'
        elif 'no such table'in msg:kind='table'
        elif 'authoriz'in msg:kind='denied'
        else:kind='invalid'
        return kind,(),None
def equal(ref,pred,ordered):
    if pred is None or ref is None:return False
    return pred==ref if ordered else Counter(pred)==Counter(ref)
def test():
    with tempfile.TemporaryDirectory()as p:
        f=Path(p)/'check.sqlite'
        c=sqlite3.connect(f)
        c.execute('CREATE TABLE inventory(name TEXT, amount INTEGER)')
        c.executemany('INSERT INTO inventory VALUES(?,?)',[('table',10),('shelf',5),('desk',3)])
        c.commit()
        c.close()
        before=f.read_bytes()
        r=bounded(connect(f))
        for q,expected in [('SELECT count(*) FROM inventory',[(3,)]),('select sum(amount) from inventory',[(18,)]),
          ('WITH items AS (select * from inventory) select name from items where amount = 3',[('desk',)])]:
            ok,t,rows=run_sql(r,q)
            assert ok=='ok' and t==('inventory',)and rows==expected,(ok,t,rows)
        bad=['UPDATE inventory SET amount=0','SELECT name FROM inventory; SELECT amount FROM inventory',
             'WITH items AS (SELECT * FROM inventory) DELETE FROM inventory','SELECT sql FROM sqlite_schema',
             'PRAGMA journal_mode','SELECT name FROM pragma_database_list()','SELECT unknownfunction(name) FROM inventory']
        for q in bad:assert run_sql(r,q)[2] is None,q
        assert run_sql(r,'SELECT amount FROM inventory WHERE amount>10')[-1]==[]
        assert equal([(1,),(3,)],[(3,),(1,)],False)
        assert not equal([(1,),(3,)],[(3,),(1,)],True)
        assert not equal([(1,),(1,)],[(1,)],False)
        r.close()
        assert before==f.read_bytes()
        print('ok',sqlite3.sqlite_version,len(bad),hasattr(sqlite3.Connection,'setlimit'))
if __name__=='__main__':test()
