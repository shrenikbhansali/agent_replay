"""Support-check the temporal and official v2 counterfactual benchmark before task design."""
from pathlib import Path
import json
from collections import Counter,defaultdict
import hashlib
D=Path(__file__).resolve().parents[1]/'external/cl-code/princeton-nlp--MQuAKE/datasets'
for k in ('T','CF-3k-v2'):
    b=(D/f'MQuAKE-{k}.json').read_bytes()
    meta=json.loads((D.parents[1]/(D.parent.name+'.json')).read_text())
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==meta['materialized'][f'datasets/MQuAKE-{k}.json']
    z=json.loads(b)
    print('dataset',k,len(z),hashlib.sha256(b).hexdigest())
    edges=Counter();idx=Counter();all_types=Counter();last=Counter();before=Counter();ordered=Counter()
    sources=defaultdict(list);keys=defaultdict(set);objs=defaultdict(set);qs=defaultdict(set)
    for x in z:
        x0=x['orig']['triples']
        x1=x['orig']['new_triples']
        t,u=x0[-1],x1[-1]
        if len(x0)==len(x1):
            ch=tuple(i for i,(v,w)in enumerate(zip(x0,x1))if v[:2]==w[:2]and v[2]!=w[2])
            idx[(len(x0),ch)]+=1
        all_types[len(x['requested_rewrite'])]+=1
        for q in x['questions']:qs[q].add((t[-1],u[-1]))
        if not(t[:2]==u[:2]and t[2]!=u[2]):continue
        edge=tuple(t+[u[2]])
        edges[edge]+=1
        before[len(x0)]+=1
        sources[edge].append(x0[0][0])
        last[t[1]]+=1
        ordered[(x0[0][1],t[1])]+=1
        keys[t[0]].add(edge)
        objs[(t[1],t[-1])].add(edge)
    print('n_how_many_rewrites',all_types,'where',idx.most_common(9),'repeat_conflict_q',sum(len(s)>1 for s in qs.values()))
    print('last step only',before,len(edges),'top repetitions',edges.most_common(4))
    print('relation',last.most_common(10),'templates',ordered.most_common(8))
    print('edge n',[(n,sum(len(set(v))>=n for v in sources.values()),sum(len(set(v))for v in sources.values()if len(set(v))>=n))for n in (1,2,3,5,10,20,30)])
    print('end key qid',len(keys),'multi',sum(len(v)>1 for v in keys.values()),'old object',len(objs),'multi',sum(len(v)>1 for v in objs.values()))

