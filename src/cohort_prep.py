"""Prepare new positions and count normalized overlap without copying prior labels."""
from cohort import *
import csv,gzip,hashlib
import sent,stats_io
from sent_prepare import clean
import pyarrow.parquet as pq


def execute():
    protocol()
    prev=sent.DEST/'keys.npz'
    assert digest(prev)==load(sent.DEST/'input.json')['keys']
    with np.load(prev) as z:
        ids=z['uid'][sent.section(1)]
        hashes=set(z['text'][sent.section(1)])
    used=np.array([int(s.split('/')[1]) for s in ids])
    remain=np.setdiff1d(np.arange(400000),used)
    assert len(used)==len(remain)//PANELS==N
    pos=np.random.default_rng(SEED).permutation(remain)
    assert len(pos)==N*PANELS and not np.intersect1d(used,pos).size
    index=np.full(400000,-1,dtype=np.int32)
    index[pos]=np.arange(len(pos))
    manifest=ROOT/'env/qa_amazon.json'
    raw=load(manifest)
    fn,=[s for s in raw['files'] if s.endswith('.parquet')]
    data=ROOT/'external/qa/amazon'/fn
    assert digest(data)==raw['files'][fn]['sha256']
    d=pq.ParquetFile(data)
    assert d.metadata.num_rows==400000
    alltext=[None]*len(pos)
    keys=np.full(len(pos),-1,dtype=np.int8)
    offset=0
    for batch in d.iter_batches(batch_size=16384):
        for i,(title,text,v) in enumerate(zip(*[batch.column(k).to_pylist() for k in ('title','content','label')]),offset):
            j=index[i]
            if j<0:continue
            assert alltext[j] is None
            alltext[j]=clean(title+' '+text)
            assert v in (0,1) and alltext[j]
            keys[j]=v
        offset+=len(batch)
    assert offset==400000 and keys.min()==0
    h=[hashlib.sha256(t.encode()).hexdigest() for t in alltext]
    textfile=DEST/'text.jsonl.gz'
    with gzip.open(textfile,'xt') as f:
        for i,t in enumerate(alltext):f.write(json.dumps([int(pos[i]),t],ensure_ascii=False)+'\n')
    keyfile=DEST/'keys.npz'
    with keyfile.open('xb') as f:np.savez(f,positions=pos,keys=keys,text=np.array(h))
    previous=set(hashes);rows=[]
    for i in range(PANELS):
        ix=base(i)
        sub=[h[j] for j in ix]
        rows.append(dict(panel=i,n=N,positive=int(keys[ix].sum()),duplicate=N-len(set(sub)),
                         overlap_64=sum(z in hashes for z in sub),earlier=sum(z in previous for z in sub)))
        previous.update(sub)
    (stats_io.RES/'cohort').mkdir(exist_ok=True,parents=True)
    stats_io.write('cohort/panels.csv',rows)
    print(rows)
    print(stamp(DEST/'input.json',dict(plan=digest(PLAN),previous=digest(prev),source=digest(manifest),
             code=digest(__file__),keys=digest(keyfile),text=digest(textfile),panel_rows=rows,
             duplicates=len(h)-len(set(h)),overlap=sum(v in hashes for v in h))))


if __name__=='__main__':execute()
