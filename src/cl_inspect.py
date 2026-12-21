"""Inspect public data support and ambiguity for a real held-out test. No learner."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq
import numpy as np
D=ROOT/'external/cl-data'
def changes():
    z=[json.loads(s) for s in (D/'changes/facts.jsonl').open()]
    ps=Counter(x['property_pid'] for x in z)
    print('raw',len(z),ps)
    ds=Counter();val=defaultdict(list);feat=defaultdict(Counter)
    for i,x in enumerate(z):
        s=sorted([v for v in x['states']if len(v['objects'])==len(v['object_qids'])==1],key=lambda w:w['year'])
        p=x['property_label']
        def values(s):return {w['object_qids'][0]for w in s}
        feat[p]['n']+=1
        feat[p]['single']+=bool(s)
        feat[p]['two']+=len(values(s))>=2
        feat[p]['three']+=len(values(s))>=3
        feat[p]['four']+=len(values(s))>=4
        feat[p]['five']+=len(values(s))>=5
        if s:
            before=values([v for v in s if v['year']<=2017]);after=values([v for v in s if v['year']>2017])
            feat[p]['change2017']+=bool(before and after-before)
            val[p].append((x['subject_label'],len(s),s[0]['objects'][0],s[-1]['objects'][0]))
        ds[(x['subject_label'],p)]+=1
    print('duplicate named keys',sum(v>1 for v in ds.values()))
    for p in feat:print(p,dict(feat[p]),val[p][:1])
def wiki():
    for file in sorted((D/'wiki/data').glob('*.parquet')):
        v=pq.read_table(file,columns=['subject','relation','object','data_source','snapshot_new']).to_pylist()
        key=defaultdict(set)
        for x in v:key[x['subject'],x['relation']].add(x['object'])
        print(file.name,len(v),len(key),Counter(len(q)for q in key.values()),Counter(k[1]for k in key).most_common(8))
def ag():
    f=next((D/'apigen/data').glob('*.parquet'))
    origin=Counter();group=defaultdict(Counter);num=Counter();examples={}
    byname=defaultdict(set);desc=defaultdict(set)
    for t in pq.ParquetFile(f).iter_batches(1024):
        for x in t.to_pylist():
            o=x['origin'];origin[o]+=1
            try:
                y=json.loads(x['answers'])
                obj=json.loads(x['tools'])
                k=y[0]['name']
                a=[z.get('function',z)for z in obj]
                names=[z['name']for z in a]
                assert k in names
                num[(o,'labeled')]+=1
                if len(y)!=1:continue
                num[(o,'single')]+=1
                p=a[names.index(k)]
                u=x['query']
                byname[k].add(o)
                desc[k].add(p['description'])
                group[o][k]+=1
                if o not in examples:examples[o]=(k,repr(u)[:90],p['description'][:75],repr(y)[:140])
            except Exception as e:num[(o,type(e).__name__)]+=1
    print('APIGen',origin,num,'examples',examples)
    for o,c in group.items():
        print(o,'names',len(c),'support',[(n,sum(x>=n for x in c.values()))for n in (10,20,40,60,100,150)],'head',c.most_common(8))
    print('all names',len(byname),'multi origin',sum(len(v)>1 for v in byname.values()),'multi description',sum(len(v)>1 for v in desc.values()))
changes();wiki();ag()

