"""Compile and run bounded, offline, read-only SQLite queries after the evaluation prompts are frozen."""
from sql_guard import test,connect,extract,bounded,stripped,run_sql,equal,stored_objects
from schema_load import SRC,digest
from sql_plan import prep,ARMS,read,htxt,sha
from skill_search import load,dumpcsv,ROOT
import numpy as np
import os,re,json,sys,csv,zipfile,tempfile,time
from pathlib import Path
from collections import defaultdict,Counter
def generated(guide,model,total,study=242):
    if study==260:
        from bundle_plan import prep as location
    elif study==264:
        from follow_plan import prep as location
    else:
        assert study==242
        location=prep
    dst=location(guide)
    source=dst/'prompts.json'
    checksum=sha(source)
    keys=sorted(load(source))
    outputs={};jobs=[]
    for part in range(total):
        files=list((ROOT/'runs').glob(f'write{study}_{guide}_{model}_{part}of{total}_*/complete.json'))
        assert len(files)==1,(part,files)
        folder=files[0].parent
        meta=load(files[0])
        assert meta['inputs']==checksum
        path=folder/'generations.jsonl'
        assert sha(path)==meta['records']
        assert all(sha(folder/'code'/k)==v for k,v in load(folder/'hashes.json').items())
        ds=[json.loads(line)for line in path.open()]
        args=load(folder/'args.json')
        assert args.get('study',242)==study
        assert [args[k]for k in ('guide','model','part','total','limit')]==[guide,model,part,total,128]
        assert len(ds)==meta['subjects'] and sorted(t['key']for t in ds)==keys[part::total]
        assert sum(len(t['ids'])for t in ds)==meta['generated']
        jobs.append(dict(id=folder.name.split('_')[-1],part=part,**meta))
        for t in ds:outputs[t['key']]=t
    assert len(outputs)==len(keys)
    return outputs,jobs

def audit_manifest(guide):
    from sql_plan import randomstream,actual,tie,softmax,scores,propose,run_tools,table_text,message
    dst=prep(guide)
    plan=load(dst/'manifest.json')
    prompts=load(dst/'prompts.json')
    cat,items,requests=map(read,['catalog','fields','requests'])
    g,w=scores(guide),scores(guide,'questions')
    allkeys=set()
    for r in plan:
        i,db=r['i'],r['db']
        c=cat[db]
        n=len(c['names'])
        goal=items[db]['tasks'][r['g']]
        assert sum(goal in row for row in c['fields'])==1
        policy=propose(softmax(g[db][r['g']]),softmax(w[db][r['u']]),randomstream(242,'start',i),tie(db,n))
        actual_log=run_tools(policy,c['fields'],goal)
        assert actual_log==r['log']
        assert requests[i][1]==db
        for k,log in actual_log.items():
            v=[table_text(c['originals'][j],c['columns'][j])for j in sorted(log)]
            text=message(c['originals'],v,requests[i][2])
            key=htxt(text)
            assert prompts[key]==text and key==r['key'][k]
            allkeys.add(key)
    assert len(allkeys)==len(prompts)
    return plan
def execute(guide,model,total,study=242):
    import sqlite3
    assert hasattr(sqlite3.Connection,'setlimit')
    test()
    t=time.monotonic()
    if study==260:
        from bundle_plan import prep as location,plan as rebuild,ARMS as labels
        dst=location(guide)
        plan,strings=rebuild(guide)
        assert plan==load(dst/'manifest.json')and strings==load(dst/'prompts.json')
    elif study==264:
        from follow_plan import prep as location,design,newarms
        dst=location(guide)
        plan,strings=design(guide)
        labels=newarms(guide)
        assert plan==load(dst/'manifest.json')and strings==load(dst/'prompts.json')
    else:
        assert study==242
        dst=prep(guide)
        plan=audit_manifest(guide)
        labels=ARMS
    out,jobs=generated(guide,model,total,study)
    if study==264:
        past=[('olmo7',model,8,260)]
        if guide=='large':past.append(('small',model,12,264))
        for v in past:
            bank,_=generated(*v)
            assert set(out).isdisjoint(bank)
            out.update(bank)
        needed={k for r in plan for k in r['key'].values()}
        assert needed<=set(out)
        out={k:out[k]for k in needed}
    dumpcsv(dst/f'{model}_jobs.csv',jobs)
    print('inputs checked',len(plan),len(out),sum(z['generated']for z in jobs),flush=True)
    bydb=defaultdict(list)
    for r in plan:bydb[r['db']].append(r)
    gold=read('answers')
    dbhash={v['db']:v['sha']for v in read('inventory')}
    schemas=read('catalog')
    data=[];ref_stats=Counter()
    with tempfile.TemporaryDirectory()as tmp,zipfile.ZipFile(SRC)as z:
        for di,(db,records)in enumerate(sorted(bydb.items())):
            path,fp=extract(z,db,Path(tmp))
            assert fp==dbhash[db]
            names=[k.lower()for k in schemas[db]['originals']]
            c=bounded(connect(path))
            for r in records:
                key=r['i']
                answer=gold[str(key)]
                sql=answer['query']
                state,seen,truth=run_sql(c,sql)
                ref_stats[state]+=1
                order=bool(re.search(r'\border\s+by\b',sql,re.I))
                ds={}
                for arm in labels:
                    k=r['key'][arm]
                    actor=out[k]
                    if k not in ds:
                        generated_sql=stripped(actor['response'])
                        ds[k]=run_sql(c,generated_sql)
                    status,refs,rows=ds[k]
                    ok=state=='ok'and status=='ok'and equal(truth,rows,order)
                    memory={names[j]for j in r['log'][arm]}
                    needs=set(seen)
                    authorized=set(refs)<=memory
                    data.append(dict(i=key,db=db,arm=arm,key=k,calls=len(memory),
                      oracle=state,nonempty=int(bool(truth)),ref_n=len(truth)if truth is not None else -1,
                      order=int(order),covered=int(bool(needs)and needs<=memory),
                      tables=len(needs),use=len(refs),valid=int(status=='ok'),status=status,
                      confirmed=int(status=='ok'and authorized),eq=int(ok),local=int(ok and authorized),
                      inp=actor['inp'],generated=len(actor['ids']),ended=int(actor['eos'])))
            c.close()
            stored_objects.cache_clear()
            assert digest(path.read_bytes())==fp
            path.unlink()
            if (di+1)%20==0:print('databases',di+1,len(data),round(time.monotonic()-t,2))
    print('references',ref_stats,'seconds',round(time.monotonic()-t,2))
    assert len(data)==len(plan)*len(labels)
    dumpcsv(dst/f'{model}_executions.csv',data)
    if study==242:summarize(data,dst,model)
    return data
KEYS=['calls','covered','valid','eq','local','confirmed','inp','generated','ended']
def summarize(data,dst,m):
    macro=[];units=[];pairs=[]
    for group in ['all','nonempty','multi','validref','empty']:
        cells=defaultdict(list)
        for r in data:
            if group=='nonempty'and (r['oracle']!='ok'or not r['nonempty']):continue
            if group=='validref'and r['oracle']!='ok':continue
            if group=='empty'and (r['oracle']!='ok'or r['nonempty']):continue
            if group=='multi'and (r['tables']<2 or r['oracle']!='ok'):continue
            cells[r['arm'],r['db']].append([r[k]for k in KEYS])
        dbs=sorted(set(x[1]for x in cells))
        if not dbs:continue
        per={}
        for a in ARMS:
            group_data=[np.asarray(cells[a,d])for d in dbs]
            flat=np.concatenate(group_data)
            sc=np.stack([v.mean(0) for v in group_data])
            per[a]=sc
            stat=dict(group=group,arm=a,dbs=len(dbs),n=len(flat))
            for agg,x in [('macro',sc),('micro',flat)]:
                macro.append(dict(**stat,agg=agg,**dict(zip(KEYS,x.mean(0)))))
            for db,q in zip(dbs,sc):
                units.append(dict(group=group,arm=a,db=db,n=len(cells[a,db]),**dict(zip(KEYS,q))))
            if group in ('all','nonempty'):
                print(group,a,len(dbs),len(flat),np.round(sc.mean(0)[:6],5),flush=True)
        w=np.random.default_rng(242).multinomial(len(dbs),np.full(len(dbs),1./len(dbs)),size=10000)
        for a in ARMS:
            for b in ARMS:
                if a==b:continue
                q=per[a]-per[b]
                ci=np.quantile(w@q/len(dbs),[.025,.975],axis=0)
                for j,k in enumerate(KEYS):pairs.append(dict(group=group,arm=a,ref=b,metric=k,n=len(q),
                    mean=q[:,j].mean(),lo=ci[0,j],hi=ci[1,j]))
    for key,table in [('aggregate',macro),('databases',units),('contrasts',pairs)]:
        dumpcsv(dst/f'{m}_{key}.csv',table)
if __name__=='__main__':execute(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])if len(sys.argv)>4 else 242)
