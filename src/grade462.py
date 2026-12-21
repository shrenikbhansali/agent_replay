"""Score private BIRD training references only after checked submission locks."""
from seal462 import *
from grade461 import analyze,clean
from querystats import dump,csvfile
from fetch462 import h
from refresh import normalize
import json,re
import numpy as np
def lookup(doc):
    src=BASE/'private/train.jsonl'
    assert sha(src)==read(OUT/'download.json')['results'][src.name]
    rows=doc['rows'];seq=collections.defaultdict(dict)
    for line in src.open():
        item=json.loads(line)
        db=item['db_id']
        key=h(db+'|'+normalize(item['question']))
        if key not in rows or key in seq[db]:continue
        assert rows[key]['db']==db and rows[key]['q']==item['question'].strip() and rows[key]['evidence']==(item['evidence']or'').strip()
        seq[db][key]=item['SQL']
    out={};meta={}
    for db,v in seq.items():
        conn=run_db(db);aux=fixed(conn)
        for u,s in v.items():
            i=int(not re.search(r'\border\s+by\b',s,re.I))
            z,fp=solve(conn,s)
            meta[u]=z
            out[u]=None if not fp else (i,fp[i])
        aux.close();conn.close();stored_objects.cache_clear()
    assert set(rows)==set(out)
    return out,meta
def run():
    os.umask(0o077)
    lock=verify();doc=load()
    ids=doc['ids'];db=np.array([doc['rows'][u]['db']for u in ids])
    gen,exe,locks=[read(OUT/(s+'.json'))for s in ('generated','execution','policies')]
    keys=sorted(gen);idx={k:i for i,k in enumerate(keys)}
    X=unpack(ids,keys,exe,gen)
    arms={g:layout('O',g) for g in 'NR'}
    assert set(locks)==set.union(*(validate(a,idx,X['fp'],locks)for a in arms.values()))
    truth,meta=lookup(doc)
    Y=np.array([[int(truth[u]is not None and (z:=exe[u][k][1])is not None and z[truth[u][0]]==truth[u][1])for u in ids]for k in keys],np.int8)
    ok=np.array([truth[u]is not None for u in ids])
    counts=collections.Counter(meta[u][0]for u in ids)
    print('reference',len(ids),counts,flush=True)
    dbs=[]
    for d in np.unique(db):
        sel=db==d
        dbs.append(dict(db=d,n=int(sel.sum()),ok=int((sel&ok).sum()),mean=float(np.mean(Y[:,sel]))))
    csvfile(OUT/'db.csv',dbs)
    np.savez_compressed(OUT/'cases.npz',ids=ids,db=db,keys=keys,Y=Y,ok=ok,**X)
    fx={};seeds=[];status=[]
    for v in 'DM':
        B=[idx[enumerated(v,k,'OB00')]for k in SEEDS]
        for name,y in [('accuracy',Y),('valid',X['fp']>=0),('length',X['out'])]:fx['direct_'+v+'_'+name]=y[B].mean(0)
    for g,a in arms.items():
        z,s=analyze(a,X,Y,idx)
        for v in 'DM':
            near=[i for i,key in enumerate(keys)if key.startswith(v)and key.split('_')[1].startswith('O'+g)]
            assert len(near)==27
            stat={m:int((X['status'][near]==m).sum())for m in sorted(set(X['status'].ravel()))}
            status.append(dict(g=g,v=v,n=len(near)*len(ids),truncated=float(1-X['eos'][near].mean()),**stat))
        for k,e in s.items():seeds.append(dict(group=g,k=k,**{x:v.mean()for x,v in e.items()}))
        for k,v in z.items():fx[g+'_'+k]=v
    for k in ('I_C','I_S','J_C','J_S','I_any','I_same_bad','D_gap_C','M_gap_C','D_gap_S','M_gap_S'):
        fx['NR_'+k]=clean(fx['N_'+k]-fx['R_'+k])
    csvfile(OUT/'status.csv',status);csvfile(OUT/'seeds.csv',seeds)
    for name,mask in [('all',np.ones(len(ids),bool)),('usable',ok)]:
        if not mask.any():continue
        a=dump(OUT,name,db,mask,fx)
        for key in ('direct_D_accuracy','direct_M_accuracy','N_D_shared_A','N_M_shared_A','N_D_gap_C','N_M_gap_C','N_I_C','N_I_S','N_J_C','R_I_C','NR_I_C'):
            print(name,key,[round(100*a[key][s],3)for s in ('mean','low','high')],flush=True)
    files={p.name:sha(p)for p in [*OUT.glob('*.csv'),OUT/'cases.npz']}
    print('done',write(OUT/'graded.json',dict(lock=sha(LOCK),source=sha(Path(__file__)),reference=counts,files=files)))
if __name__=='__main__':run()
