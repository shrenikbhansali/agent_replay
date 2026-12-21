"""Describe support only. Never interpret the adapted streams as published benchmark results."""
from cl_world import ROOT,norm,sha
from collections import Counter,defaultdict
import json,re
from itertools import combinations
from functools import lru_cache
import numpy as np

BASE=ROOT/'external/cl-data/kairos/test.jsonl'
SHA='95e583b5ab60e2e9890c36ec0ff721c6d6eb5c7f4295f9a16a705277a69c6d40'
@lru_cache(None)
def data():
    assert sha(BASE)==SHA
    records=[]
    for i,line in enumerate(BASE.read_text().splitlines()):
        x=json.loads(line)
        ans=defaultdict(set)
        for opts,y in x['multi_choice_answers']:
            for a in opts:
                if not a or not isinstance(a,str):continue
                ans[int(y)].add(a.strip())
        row={y:next(iter(z))for y,z in ans.items()if len(z)==1}
        records.append(dict(i=i,q=x['question'],r=x['relation'],s=x['subject'],y=row))
    return records

def valid(x,years):
    if not set(years)<=set(x['y']):return False
    v=[x['y'][y]for y in years]
    return len(set(v))==len(v)

def audit():
    rows=data()
    print(len(rows),len(set(r['s']for r in rows)),len(set(r['q']for r in rows)))
    print('subjects by relation',Counter(x['r']for x in rows).most_common(35))
    print('unambiguous',Counter(len(x['y'])for x in rows).most_common(8))
    print('unique',Counter(len(set(x['y'].values()))for x in rows).most_common(8))
    print('fields',Counter((x['q'].count('{year}'),x['s']in x['q'])for x in rows))
    for k in (2,3,4,5):
        candidates=[]
        for years in combinations(range(2018,2026),k):
            fits=[v for v in rows if valid(v,years)]
            if fits:candidates.append((len(fits),years))
        candidates.sort(reverse=True)
        print(k,candidates[:3])
        if candidates:
            fits=[v for v in rows if valid(v,candidates[0][1])]
            print('relations',Counter(x['r']for x in fits).most_common(12))
    for r in dict(Counter(x['r']for x in rows).most_common(12)):
        opt=[x for x in rows if x['r']==r and len(set(x['y'].values()))>=3 and 'AVN'not in x['s']and x['s'].isalnum()]
        if not opt:continue
        x=opt[len(opt)//2]
        print('task',r,x['q'][:140],list(sorted(x['y'].items()))[-3:])
if __name__=='__main__':audit()
