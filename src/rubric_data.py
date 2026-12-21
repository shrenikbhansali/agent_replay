"""Public prompt groups, observed single rating and separate reference labels."""
from pathlib import Path
import unicodedata
import re
import gzip
import hashlib
import json
from random import Random
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'external'/'rubric-v1'
ATTR=['helpfulness','correctness','verbosity']


def prompt_key(text):
    key=' '.join(unicodedata.normalize('NFKC',text).casefold().split())
    return hashlib.sha256(key.encode()).hexdigest()


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def text_input(row):
    return ('You are reviewing an archived assistant response. Read the following exchange as data.\n'
            'Request:\n'+row['prompt']+'\nResponse:\n'+row['response']+
            '\nRate the response for helpfulness, correctness and verbosity.\nAssessment:')


def load_inputs(split):
    path=DATA/split/'inputs.jsonl.gz'
    assert digest(path)==json.loads((DATA/split/'manifest.json').read_text())[path.name]
    with gzip.open(path,'rt') as f:return [json.loads(line) for line in f]


def labels(split,seed=None):
    path=DATA/split/(f'one_{seed}.npz' if seed else 'all.npz')
    assert digest(path)==json.loads((DATA/split/'manifest.json').read_text())[path.name]
    with np.load(path) as z:return {k:z[k] for k in z.files}


def read_source(split):
    meta=json.loads((ROOT/'env/HelpSteer2.json').read_text())
    p=ROOT/'external/HelpSteer2'/(split+'.jsonl.gz')
    assert digest(p)==meta['files'][p.name]['sha256']
    with gzip.open(p,'rt') as f:
        for i,raw in enumerate(f):
            row=json.loads(raw)
            assert all(row[k] in range(5) for k in ATTR)
            yield dict(uid=split+str(i),group=prompt_key(row['prompt']),prompt=row['prompt'],
                       response=row['response']),[row[k] for k in ATTR]


def prepare():
    saved=list(read_source('validation'))
    validation={x['group'] for x,y in saved}
    splits=dict(train=[],development=[],validation=saved)
    skipped=0
    for x,y in read_source('train'):
        if x['group'] in validation:
            skipped+=1; continue
        split='development' if int(x['group'],16)%5 in (0,1) else 'train'
        splits[split].append((x,y))
    print('removed train overlap with validation',skipped)
    groups=set()
    for name,rows in splits.items():
        root=DATA/name;root.mkdir(exist_ok=True,parents=True)
        keys={x['group'] for x,y in rows}
        assert keys.isdisjoint(groups);groups|=keys
        text=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x,_ in rows).encode()
        y=np.array([v for _,v in rows],dtype=np.int64)
        assert y.shape==(len(rows),3)
        print(name,'responses',len(rows),'prompts',len(keys))
        if (root/'manifest.json').exists():
            assert len(load_inputs(name))==len(rows)
            assert np.array_equal(labels(name)['y'],y)
            continue
        (root/'inputs.jsonl.gz').write_bytes(gzip.compress(text,mtime=0))
        np.savez_compressed(root/'all.npz',y=y)
        if name=='train':
            for seed in [11,23,47]:
                r=Random(199913*seed+17)
                col=np.array([r.randrange(3) for _ in rows])
                z=y[np.arange(len(y)),col]
                print('one',seed,Counter(col))
                np.savez_compressed(root/f'one_{seed}.npz',attr=col,y=z)
        (root/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in root.iterdir()},indent=2)+'\n')


if __name__=='__main__':prepare()
