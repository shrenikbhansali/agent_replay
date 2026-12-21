"""Project only the training question, human evidence and schema to the public task file."""
import agent_signals
from fetch462 import BASE,ROOT,OUT,check,sha,read,write,h
from schema_load import connect
from pathlib import Path
from collections import Counter
from refresh import normalize
import os,re,json
TASK=OUT/'public.json'
def ident(n):return ('"'+n.replace('"','""')+'"')if not re.fullmatch('[A-Za-z_][A-Za-z_0-9]*',n)else n
def category(n):
    if re.search('INT|DOUBLE|FLOAT|REAL|NUM|DECIM|BIT|MONEY',n,re.I):return 'number'
    if re.search('TIME|DATE',n,re.I):return 'time'
    return 'text'
def schema(path):
    c=connect(path)
    names=[r[0]for r in c.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")if not r[0].lower().startswith('sqlite_')]
    tables=[];fk=[]
    for name in names:
        args=(name,)
        columns=[[ident(t[1]),category(t[2])]for t in c.execute('SELECT * FROM pragma_table_info(?)',args)]
        assert columns
        tables.append([ident(name),columns])
        for row in c.execute('SELECT * FROM pragma_foreign_key_list(?)',args):
            if row[2]and row[3]and row[4]:fk.append([ident(name)+'.'+ident(row[3]),ident(row[2])+'.'+ident(row[4])])
    c.close()
    return dict(tables=tables,fks=fk)
def features(tables):
    key=lambda v: re.sub('[^a-z0-9]','',v.lower())
    return {(key(name),key(col))for name,cols in tables for col,t in cols}
def signature():
    return {p.name:sha(p)for p in (Path(__file__),OUT/'download.json',ROOT/'src/schema_load.py',ROOT/'src/refresh.py',
        ROOT/'results/skills/spider/catalog_train.json',ROOT/'notes/462_pre.md',ROOT/'notes/462_catalog.md')}
def project(raw,chosen):
    data={db:{} for db in chosen}
    counts=Counter()
    for i,row in enumerate(raw.open()):
        r=json.loads(row)
        db=r['db_id']
        if db not in data:continue
        q=r['question'].strip()
        ev=(r['evidence']or'').strip()
        counts[db]+=1
        if not normalize(q):continue
        k=h(db+'|'+normalize(q))
        data[db].setdefault(k,dict(q=q,db=db,evidence=ev))
    return data,counts
def run():
    os.umask(0o077)
    items=check()
    tables={p.stem:schema(p)for a,item,p in items[1:]}
    raw,counts=project(items[0][2],tables)
    catalog=read(ROOT/'results/skills/spider/catalog_train.json')
    old={s:features(zip(t['originals'],t['columns']))for s,t in catalog.items()}
    new={db:features(t['tables'])for db,t in tables.items()}
    req={};stats={}
    for db,t in new.items():
        overlap,match=max((len(t&j)/len(t|j),name)for name,j in old.items())
        def cols(s):return {k for a,k in s}
        ov2,match2=max((len(cols(t)&cols(j))/len(cols(t)|cols(j)),name) for name,j in old.items())
        exclude=(overlap>=.5 or ov2>=.65)
        rows=raw[db];ids=[]if exclude else sorted(rows)[:16]
        req.update({k:rows[k] for k in ids})
        stats[db]=dict(n=counts[db],unique=len(rows),selected=len(ids),columns=len(t),jaccard=overlap,nearest=match,column=ov2,match2=match2,exclude=exclude)
        print(db,counts[db],len(rows),len(ids),len(t),round(overlap,3),match,round(ov2,3),match2,exclude,flush=True)
    assert len(req)==sum(t['selected']for t in stats.values())
    print('exposed',len(tables),len(req),write(TASK,dict(fields=tables,requests=req,stats=stats,files=signature())))
if __name__=='__main__':run()
