"""Archive successful executions with the *generated* dependencies. No reference program or result rows."""
from collections import defaultdict,Counter
from pathlib import Path
import csv,json,sys,tempfile,zipfile
from schema_public import OUT,read,htxt
from schema_load import SRC,digest,docwrite,extract,connect
from sql_guard import stripped,run_sql,bounded,stored_objects,test
from sql_score import generated
from sql_plan import prep as plan242, ARMS as modes242
from bundle_plan import prep as plan260, ARMS as modes260
from skill_search import load,dumpcsv,sha
DST=OUT/'catalog263'
def split(questions,n=3):
    # Greedy size balancing. No rewards or labels.
    loads=[0]*n
    assignment={}
    for db in sorted(questions,key=lambda x:(-len(questions[x]),htxt('study263/balance/'+x))):
        j=loads.index(min(loads))
        loads[j]+=len(questions[db])
        assignment[db]=j
    return assignment
def build(m,code):
    assert code in (242,260)
    source,arms,shards=(plan242,modes242,14)if code==242 else (plan260,modes260,8)
    d=source(m);p=load(d/'manifest.json')
    output,jobs=generated(m,m,shards,code)
    with (d/f'{m}_executions.csv').open()as f:
        outcomes={(int(x['i']),x['arm']):x for x in csv.DictReader(f)}
    assert len(outcomes)==len(p)*len(arms)
    queries=read('requests');catalog=read('catalog')
    dbhash={z['db']:z['sha']for z in read('inventory')}
    packed=defaultdict(list)
    for r in p:packed[r['db']].append(r)
    folds=split(packed)
    for db in packed:assert len(packed[db])==sum(1 for i,d,q in queries if d==db)
    print(code,'folds',Counter(folds.values()))
    all_rows={k:[]for k in arms}
    with tempfile.TemporaryDirectory()as tmp,zipfile.ZipFile(SRC)as z:
        for db,records in sorted(packed.items()):
            path,fp=extract(z,db,Path(tmp))
            assert dbhash[db]==fp
            c=bounded(connect(path))
            names=catalog[db]['names']
            originals=catalog[db]['originals']
            cols=catalog[db]['columns']
            did={s.lower():idx for idx,s in enumerate(originals)}
            for r in records:
                i=r['i'];q=queries[i][2]
                assert queries[i][0]==i and queries[i][1]==db
                cache={}
                for mode in arms:
                    row=outcomes[i,mode]
                    key=row['key']
                    assert r['key'][mode]==key and row['db']==db
                    pred=output[key]
                    obs=r['log'][mode]
                    if key not in cache:
                        sql=stripped(pred['response'])
                        status,used,_=run_sql(c,sql)
                        actual=sorted(did[t]for t in used)
                        cache[key]=(sql,status,actual)
                    sql,status,actual=cache[key]
                    assert status==row['status']and len(actual)==int(row['use'])
                    eq=bool(int(row['eq']))
                    assert int(eq and set(actual)<=set(obs))==int(row['local'])
                    # The support estimated by the receiving model is derived from self-generated SQL.
                    legal=set(actual)<=set(obs) and status=='ok'
                    entry=dict(i=i,u=r['u'],g=r['g'],db=db,fold=folds[db],q=q,names=names,originals=originals,
                          visited=obs,columns={j:cols[j]for j in obs},table=actual,source=key,sql=sql,
                          status=status,correct=int(eq),closed=int(legal and eq),inp=int(row['inp']),gen=int(row['generated']))
                    if eq:assert len(actual)>=1
                    all_rows[mode].append(entry)
            c.close();stored_objects.cache_clear()
            assert digest(path.read_bytes())==fp
            path.unlink()
    index=dict(questions=len(p),outputs=len(output),study=code,folds=folds,hashes={})
    for mode,labels in all_rows.items():
        h=docwrite(DST/f'{code}_{mode}.json',labels)
        index['hashes'][mode]=h
        print(code,mode,len(labels),sum(y['correct']for y in labels),sum(y['closed']for y in labels),h[:8],flush=True)
    docwrite(DST/f'{code}_sources.json',index)
if __name__=='__main__':
    test()
    DST.mkdir(exist_ok=True)
    for c in sys.argv[1:]:build('olmo7',int(c))
