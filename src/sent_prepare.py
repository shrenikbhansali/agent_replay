"""Extract the three immutable test sets, separating inputs from keys."""
from sent import *
import stats_io as io
import gzip,html,re,sys
sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq


def clean(text):
    return ' '.join(re.sub(r'<br\s*/?>',' ',html.unescape(text),flags=re.I).split())


def prepare():
    rows=[];labels=[];uid=[];input_hash=[];sources={};dup=set()
    data=DEST/'text.jsonl.gz'
    with gzip.open(data,'xt',encoding='utf-8') as f:
        for name,N in SPLITS.items():
            p=ROOT/'env'/f'qa_{name}.json'
            man=load(p)
            sources[name]=digest(p)
            fn,=[s for s in man['files'] if s.endswith('.parquet')]
            file=ROOT/'external/qa'/name/fn
            assert digest(file)==man['files'][fn]['sha256']
            source=pq.ParquetFile(file)
            assert source.metadata.num_rows==ORIGINAL[name]
            keep=np.ones(ORIGINAL[name],bool)
            if N!=len(keep):
                keep[:]=False
                keep[np.random.default_rng(SEED).choice(len(keep),N,replace=False)]=True
            n=0;offset=0;counts=[0,0];strings=set();overlap=0
            for chunk in source.iter_batches(batch_size=16384):
                text=(chunk.column('content').to_pylist() if name=='amazon' else chunk.column('text').to_pylist())
                if name=='amazon':
                    text=[t+' '+v for t,v in zip(chunk.column('title').to_pylist(),text)]
                for pos,(t,y) in enumerate(zip(text,chunk.column('label').to_pylist()),start=offset):
                    if not keep[pos]:continue
                    u=clean(t)
                    assert u and y in (0,1)
                    key=name+'/'+str(pos)
                    g=hashlib.sha256(u.encode()).hexdigest()
                    f.write(json.dumps([key,u],ensure_ascii=False)+'\n')
                    overlap+=int(g in dup)
                    counts[y]+=1;n+=1
                    strings.add(g)
                    uid.append(key);labels.append(y);input_hash.append(g)
                offset+=len(text)
            assert offset==len(keep) and n==N
            dup.update(strings)
            rows.append(dict(dataset=name,n=n,negative=counts[0],positive=counts[1],
                             duplicates=n-len(strings),earlier_split=overlap,source=offset,revision=man['revision']))
    assert len(uid)==len(set(uid))==sum(SPLITS.values())
    p=DEST/'keys.npz'
    with p.open('xb') as f:np.savez(f,y=np.array(labels,dtype=np.int8),uid=np.array(uid),text=np.array(input_hash))
    io.write('sentiment/input.csv',rows)
    print(rows)
    print(stamp(DEST/'input.json',dict(sources=sources,text=digest(data),keys=digest(p),
                                        plan=digest(PLAN),source=digest(__file__))))


if __name__=='__main__':prepare()
