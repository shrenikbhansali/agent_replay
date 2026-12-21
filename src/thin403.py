"""403. Produce row-deletion perturbations of a verified benchmark database in isolation.
No answers needed. Preserve the original parent relation for surviving rows."""
import re,random,collections,sqlite3,hashlib,itertools
from schema_load import dbpath,digest
from draftexec import bounded,stored_objects
RATES=(.05,.10,.15,.20,.25,.35)
def quote(s):
    assert isinstance(s,str)and '\x00'not in s
    return '"'+s.replace('"','""')+'"'
def rawcopy(payload):
    c=sqlite3.connect(':memory:');c.deserialize(payload)
    c.execute('PRAGMA trusted_schema=OFF')
    c.execute('PRAGMA temp_store=MEMORY')
    c.execute('PRAGMA foreign_keys=OFF')
    assert not c.execute("SELECT name FROM sqlite_master WHERE type IN ('trigger','view') OR upper(sql) like 'CREATE VIRTUAL%'").fetchall()
    return c
def index(payload,schema):
    c=rawcopy(payload)
    tabs={t[0].lower():t[0]for t in c.execute("SELECT name FROM sqlite_master WHERE type='table'AND name NOT LIKE 'sqlite_%' ORDER BY name")}
    assert all(t.lower()in tabs or t.lower()=='sqlite_sequence'for t in schema['table_names_original'])
    columns={t:{r[1].lower():r[1]for r in c.execute('PRAGMA table_info('+quote(t)+')')}for t in tabs.values()}
    assert all('rowid'not in v for v in columns.values())
    rows={t:[r[0]for r in c.execute('SELECT rowid FROM '+quote(t)+' ORDER BY rowid')]for t in tabs.values()}
    def bcol(i):
        j,n=schema['column_names_original'][i];assert j>=0
        t=tabs[schema['table_names_original'][j].lower()]
        return t,columns[t][n.lower()]
    keys=set()
    for a,b in schema['foreign_keys']:
        child,x=bcol(a);parent,y=bcol(b)
        keys.add((child,parent,((x,y),)))
    for child in tabs.values():
        part=collections.defaultdict(list)
        for i,j,t,x,y,*args in c.execute('PRAGMA foreign_key_list('+quote(child)+')'):
            t=tabs[t.lower()]
            if y is None:
                pk=sorted((r[5],r[1])for r in c.execute('PRAGMA table_info('+quote(t)+')')if r[5])
                y=pk[j][1]
            part[t,i].append((j,columns[child][x.lower()],columns[t][y.lower()]))
        for (parent,_),l in part.items():keys.add((child,parent,tuple((x,y)for _,x,y in sorted(l))))
    links=[];plans=[]
    for a,b,pairs in sorted(keys):
        # Apply the parent's affinity and collation first, including cross-type links.
        s='SELECT a.rowid,b.rowid FROM '+quote(a)+' a JOIN '+quote(b)+' b ON '+' AND '.join('b.'+quote(y)+' = +a.'+quote(x)for x,y in pairs)
        cross=collections.defaultdict(set)
        for i,j in c.execute(s):cross[i].add(j)
        links.extend((a,i,b,js)for i,js in sorted(cross.items()))
        plans.append((a,b,s,set(cross)))
    c.close()
    return rows,links,plans
def copies(db,payload,expected,schema):
    assert db==schema['db_id']and digest(payload)==expected and payload.startswith(b'SQLite format 3\0')
    rows,links,plans=index(payload,schema)
    for seed,rate in enumerate([0.]+list(RATES)):
        c=rawcopy(payload)
        rng=random.Random('thin403/'+db+'/'+str(seed))
        remove={t:{i for i in ids if rng.random()<rate}for t,ids in rows.items()}
        initial=sum(map(len,remove.values()))
        changed=True
        while changed:
            changed=False
            for a,i,b,js in links:
                if i not in remove[a]and js<=remove[b]:
                    remove[a].add(i);changed=True
        for t,ids in remove.items():
            c.executemany('DELETE FROM '+quote(t)+' WHERE rowid=?',[(i,)for i in sorted(ids)])
        c.commit();c.execute('PRAGMA query_only=ON')
        for t,ids in remove.items():
            assert set(x[0]for x in c.execute('SELECT rowid FROM '+quote(t)))==set(rows[t])-ids
        for a,b,s,matched in plans:
            assert matched-remove[a]=={i for i,j in c.execute(s)}
        assert c.execute('PRAGMA quick_check').fetchall()==[('ok',)]
        info=dict(db=db,copy=seed,rate=rate,tables=len(rows),keys=len(plans),links=len(links),rows=sum(map(len,rows.values())),
                  initial=initial,dropped=sum(map(len,remove.values())),unchanged=sum(not ids for ids in remove.values()),
                  empty=sum(len(rows[t])==len(ids)for t,ids in remove.items()),digest=digest(c.serialize()))
        yield info,bounded(c)
        c.close();stored_objects.cache_clear()

if __name__=='__main__':
    from drafts import SRC,OUT,read,ROOT,sha
    import csv,json,zipfile
    panel=OUT/'learn348'/'tree395'/'apply396_7_M_3731'
    assert sha(panel/'cases.csv')==read(panel/'measured.json')['files']['cases.csv']
    with (panel/'cases.csv').open()as f:dev=sorted(set(x['db']for x in csv.DictReader(f)))
    assert len(dev)==28
    with zipfile.ZipFile(SRC)as z:
        meta={b['db_id']:b for b in json.loads(z.read('spider_data/tables.json'))}
        fp={v['db']:v['sha']for v in read(OUT/'inventory_train.json')}
        for db in dev:
            v=[d for d,c in copies(db,z.read(dbpath(db)),fp[db],meta[db])]
            print('schema',db,v[0]['keys'],v[0]['rows'],v[0]['empty'],[d['dropped']for d in v[1:]],flush=True)

