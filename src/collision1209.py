"""Check exact and structural overlap using only database metadata and row counts."""
import os,sys,sqlite3
from pathlib import Path
import native1209 as e
from native1209 import load,freeze,hx,bank,OUT
def meta(db):
    def quote(x):return '"'+x.replace('"','""')+'"'
    seen={}
    for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        fields=[str(c[1]).lower()for c in db.execute('PRAGMA table_info('+quote(name)+')')]
        n=db.execute('SELECT COUNT(*) FROM '+quote(name)).fetchone()[0]
        seen[name.lower()]=dict(n=n,fields=fields)
    return seen
def run():
    e.cpu();e.gate()
    _,train,_,_,lessons=bank.resources()
    fitted=[train[q['id']]for q in lessons['both']]
    train_names={x['db']for x in fitted}
    tasks=e.contents('bird')[0]
    bird_names={x['db']for x in tasks}
    overlap=sorted(train_names&bird_names)
    assert overlap==['formula_1']
    name,=overlap
    items={}
    for corpus in ('spider','bird'):
        with e.archive(corpus)as z,e.connect(z,corpus,name)as (db,sig):
            book=meta(db)
            items[corpus]=dict(schema=book,hash=sig,count=len(book))
    a,b=(items[c]['schema']for c in ('spider','bird'))
    common=set(a)&set(b)
    same=[k for k in common if a[k]['fields']==b[k]['fields']]
    rows=[k for k in same if a[k]['n']==b[k]['n']]
    result=dict(job=os.environ['SLURM_JOB_ID'],registered=e.sha(e.REG),name=name,
            training=sum(z['db']==name for z in fitted),development=sum(z['db']==name for z in tasks),
            sizes=[len(a),len(b)],identity=items['spider']['hash']==items['bird']['hash'],
            matching_tables=len(common),matching_fields=len(same),matching_rows=len(rows),
            metadata={k:dict(schema=hx(v['schema']),digest=v['hash'])for k,v in items.items()})
    print(result,flush=True)
    freeze(OUT/'collision.json',result)
if __name__=='__main__':
    os.umask(0o077);run()
