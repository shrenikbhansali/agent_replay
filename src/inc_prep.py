"""Private deterministic extraction, test exclusions and randomization for note 55."""
from inc import *
from collections import Counter
import gzip

sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq


def source(task,which):
    manifest=load(ROOT/f'env/qa_{SETS[task]}.json')
    (file,)=tuple(path for path in manifest['files'] if '/'+which+'-' in path)
    path=ROOT/f'external/qa/{SETS[task]}'/file
    assert digest(path)==manifest['files'][file]['sha256']
    return path


def read(task,which):
    for chunk in pq.ParquetFile(source(task,which)).iter_batches(batch_size=16384):
        if task==0:
            a,d,y=chunk.column('title').to_pylist(),chunk.column('content').to_pylist(),chunk.column('label').to_pylist()
            for u,v,j in zip(a,d,y):
                assert isinstance(u,str) and isinstance(v,str) and 0<=j<14
                yield ' '.join((u+' '+v).split()),j
        else:
            t,y=chunk.column('text').to_pylist(),chunk.column('label').to_pylist()
            for u,j in zip(t,y):
                assert isinstance(u,str) and 0<=j<4
                yield ' '.join(u.split()),14+j


def main():
    seen=Counter();n=[];meta={};test=[];inputs=[];trdata=[];indices={};train_hash=[]
    for j,s in enumerate(SETS):
        z=list(read(j,'test'))
        assert len(z)==TEST[j]
        text,y=zip(*z)
        assert '' not in text
        n.append(dict(task=s,split='test',source=len(z),exact_overlaps=sum(seen[t]>0 for t in text),
            within_duplicates=len(text)-len(set(text)),selected=len(z)))
        seen.update(text)
        inputs.extend(text);test.extend(y)
    test_file=DEST/'test_keys.npz'
    np.savez(test_file,grades=np.asarray(test,dtype=np.int16))
    for j,s in enumerate(SETS):
        pool=TRAIN[j]
        ok=np.ones(pool,bool)
        train=list(read(j,'train'))
        assert len(train)==pool
        train_count=Counter()
        for i,(t,y) in enumerate(train):
            if t in seen or not t:ok[i]=False
            train_count[t]+=1
        pick={}
        for seed in SEEDS:
            seq=np.random.default_rng(8451+seed*7351+871*j).choice(np.flatnonzero(ok),4096,replace=False)
            indices[f'{s}_{seed}']=seq
            uids=[]
            for v in seq:
                if v not in pick:
                    pick[v]=len(inputs)
                    t,y=train[v]
                    assert t not in seen and t
                    inputs.append(t);trdata.append(y)
                    train_hash.append(hashlib.sha256(t.encode()).hexdigest())
                uids.append(pick[v])
            indices[f'index_{s}_{seed}']=np.array(uids)
        n.append(dict(task=s,split='train',source=pool,exact_overlaps=int((~ok).sum()),
            within_duplicates=pool-len(train_count),selected=len(pick),seeds=len(SEEDS)))
        print(n[-1])
        del train,train_count
    p=DEST/'inputs.jsonl.gz'
    with gzip.GzipFile(str(p),'wb',mtime=0) as g:
        for s in inputs:g.write((json.dumps(s,ensure_ascii=False)+'\n').encode())
    tr=DEST/'train.npz'
    np.savez(tr,y=np.asarray(trdata,dtype=np.int16),**indices)
    meta={q.name:digest(q) for q in (test_file,tr,p)}
    meta.update(texts=len(inputs),inventory=n,prompt=[PREFIX,SUFFIX],train_unique=len(set(train_hash)))
    freeze(DEST/'extraction.json',meta)
    write('increment/inputs.csv',n)
    info=[]
    for sid,(task,model,seed) in enumerate(CASES):
        work=directory(sid);work.mkdir(exist_ok=True)
        side=np.random.default_rng(planseed(sid,'side')).integers(0,2,size=TEST[task],dtype=np.int8)
        fold=np.random.default_rng(planseed(sid,'folds')).permutation(len(side))
        np.savez(work/'assignment.npz',side=side,fold=fold)
        record=dict(id=sid,task=task,model=model,seed=seed,source=digest(DEST/'extraction.json'),
          file=digest(work/'assignment.npz'),x=int((side==0).sum()),y=int((side==1).sum()),
          plan=digest(ROOT/'notes/55_impossible.md'),budget=TEST[task]//500)
        freeze(link(sid,'first'),record)
        info.append(record)
    write('increment/randomization.csv',info)
    print(n,meta['texts'],len(info))


if __name__=='__main__':main()
