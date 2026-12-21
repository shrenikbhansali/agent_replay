"""Construct independent public workloads. No catalog rows or gold SQL go into a scoring window."""
from skill_nouns import DST
import hashlib
OUT=DST/'spider'
def htxt(s):
    return hashlib.sha256(s.encode()).hexdigest()
import json
from collections import Counter
def wordform(s):
    return ' '.join(s.replace('_',' ').split())
def read(kind,part='train'):
    return json.loads((OUT/f'{kind}_{part}.json').read_text())
def public(kind,part='train'):
    assert kind in ('fields','questions')
    return OUT/f'{kind}_{part}.json'
def export(part='train'):
    from schema_load import docwrite
    cat=read('catalog',part)
    queries=read('requests',part)
    for kind in ('fields','questions'):
        data={}
        for db,item in cat.items():
            names=item['names']
            if kind=='fields':
                keys=sorted(set(q for v in item['fields']for q in v))
                assert all(keys)
            else:
                keys=[q for j,d,q in queries if d==db]
            data[db]=dict(tasks=keys,actions=names)
        path=public(kind,part)
        digest=docwrite(path,data)
        print(kind,len(data),sum(len(x['tasks'])for x in data.values()),sum(len(x['tasks'])*len(x['actions'])for x in data.values()),digest)
def prompt(task,action,k,kind='fields'):
    a=wordform(action)
    if kind=='fields':
        q=wordform(task)
        if k==0:return f'In a database, is "{q}" a likely column of the "{a}" table? Answer yes or no.\nAnswer:'
        if k==1:return f'Task: find the field "{q}" in a relational database.\nProposed action: inspect the table "{a}".\nIs this likely to be the right table? Answer yes or no.\nAnswer:'
    if kind=='questions'and k==0:
        return f'Database question: {task}\nWould an SQL query answering this question need the table "{a}"? Answer yes or no.\nAnswer:'
    raise ValueError((kind,k))
def texts(rec,kind):
    return [prompt(t,a,k,kind)for k in range(2 if kind=='fields'else 1)for t in rec['tasks']for a in rec['actions']]
if __name__=='__main__':export()
