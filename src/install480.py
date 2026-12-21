"""Verify history programs against both physical installations before constructing requests."""
from catalog480 import ROOT,OUT,HIST,SRC,SPLIT,CAT,data,slots,names,rename,sha,read,write
from drafts import OUT as SQL
from draftexec import selftest,bounded,connect,extract,stored_objects,fixed,solve
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
import os,sys,zipfile,sqlite3,tempfile,shutil
BOARD=OUT/'installations.json'
def sources():
    return {p.name:sha(p)for p in (Path(__file__),CAT,HIST,SPLIT,SQL/'inventory_train.json',ROOT/'notes/480_install.md',
           ROOT/'src/catalog480.py',ROOT/'src/history480.py',ROOT/'src/draftexec.py',ROOT/'src/sql_guard.py')}
def board():
    v,g,x,c=data();z=read(BOARD)
    assert sources()==z['files'] and sqlite3.sqlite_version==z['version']
    return v,g,x,z['accepted']
def assignments(option):
    a,b=option['pair']
    return [{a:k,b:j}for k,j in (slots,slots[::-1])]
def quoted(k):return '"'+k.replace('"','""')+'"'
def changes(path,dest,table,install):
    shutil.copyfile(path,dest)
    c=sqlite3.connect(str(dest))
    try:
        c.execute('PRAGMA trusted_schema=OFF')
        c.execute('PRAGMA temp_store=MEMORY')
        orig=[r[1]for r in c.execute('PRAGMA table_info('+quoted(table)+')')]
        mapped={k.lower():v for k,v in install.items()}
        assert {n.lower()for n in orig}>=set(mapped)
        assert not set(mapped.values()).intersection(n.lower()for n in orig)
        with c:
            for k,y in install.items():
                c.execute('ALTER TABLE '+quoted(table)+' RENAME COLUMN '+quoted(k)+' TO '+quoted(y))
        new=[r[1]for r in c.execute('PRAGMA table_info('+quoted(table)+')')]
        assert new==[mapped.get(n.lower(),n)for n in orig]
    finally:c.close()
@contextmanager
def worlds(z,db,option):
    expected={r['db']:r['sha'] for r in read(SQL/'inventory_train.json')}
    with tempfile.TemporaryDirectory()as folder:
        tmp=Path(folder);p,fp=extract(z,db,tmp)
        assert fp==expected[db]
        paths=[p]
        for i,install in enumerate(assignments(option)):
            dest=tmp/('local'+str(i)+'.db')
            changes(p,dest,option['table'],install);paths.append(dest)
        conns=[]
        try:
            for q in paths:
                c=bounded(connect(q));conns.extend([c,fixed(c)])
            yield conns[::2]
        finally:
            for c in conns:c.close()
            stored_objects.cache_clear()
def check():
    selftest()
    v,g,x,c=data();app=x['approved']
    assert sha(SRC)==v['table']
    actual={};exc={};issues=Counter();hist=Counter();future=Counter()
    with zipfile.ZipFile(SRC)as z:
        for db,rows in c.items():
            if not rows:exc[db]='empty';continue
            opt=rows[0];assign=assignments(opt);accepted={};discards={}
            try:
                with worlds(z,db,opt)as (native,left,right):
                    for u in g[db]['early']:
                        if u not in app:continue
                        text=app[u];base=solve(native,text)[1]
                        assert base is not None
                        new=[rename(text,a)for a in assign]
                        vals=[solve(t,q)for t,q in zip((left,right),new)]
                        if not all(k[1]==base for k in vals):
                            status=','.join(k[0][0]for k in vals)
                            discards[u]=status;issues[status]+=1;continue
                        accepted[u]=new
            except sqlite3.Error as e:
                print('cannot install',db,str(e));exc[db]='installation';continue
            one=[[u for u in part if u in accepted]for part in opt['unique']]
            both=[u for u in opt['both']if u in accepted]
            s=sum(map(bool,one))
            if s==0:exc[db]='no retained distinct support';continue
            assert all(accepted[u][0]!=accepted[u][1]for part in one for u in part)
            actual[db]=dict(table=opt['table'],pair=opt['pair'],one=one,both=both,history=accepted,sides=s,discard=discards)
            hist[s]+=len(accepted);future[s]+=len(g[db]['future'])
            print('kept',db,s,list(map(len,one)),len(both),len(accepted),len(discards))
    print('db',Counter(v['sides'] for v in actual.values()),'hist',hist,'future',future,'issues',issues,'excluded',exc)
    print('receipt',write(BOARD,dict(files=sources(),version=sqlite3.sqlite_version,accepted=actual,excluded=exc)))
if __name__=='__main__':
    os.umask(0o077);check()
