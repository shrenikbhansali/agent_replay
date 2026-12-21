"""One ternary preference label, randomly chosen from two public human protocols."""
import gzip
import hashlib
import json
from random import Random
from collections import defaultdict,Counter
import numpy as np
import rubric_data as rd

ROOT=rd.ROOT
DATA=ROOT/'external'/'judgment-v1'


def text_input(x):
    return ('Review two archived answers to the same question. You are comparing the helpfulness of these answers.\n'
            'User request:\n'+x['prompt']+'\nAnswer one:\n'+x['first']+'\nAnswer two:\n'+x['second']+
            '\nPredict which response received the higher individual rating and which was preferred when compared directly.\nAssessment:')


def load_inputs(split):
    src=DATA/split/'inputs.jsonl.gz'
    assert rd.digest(src)==json.loads((src.parent/'manifest.json').read_text())[src.name]
    with gzip.open(src,'rt') as f:return [json.loads(line) for line in f]


def labels(split,seed=None):
    src=DATA/split/(f'one_{seed}.npz' if seed else 'all.npz')
    assert rd.digest(src)==json.loads((src.parent/'manifest.json').read_text())[src.name]
    with np.load(src,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def prepare():
    by=defaultdict(list)
    for split in ('train','validation'):
        for x,y in rd.read_source(split):
            by[(x['prompt'],x['response'])].append((split,y[0]))
    raw=ROOT/'external/HelpSteer2/preference/preference.jsonl.gz'
    assert rd.digest(raw)==json.loads((ROOT/'env/HelpSteer2.json').read_text())['files']['preference/preference.jsonl.gz']['sha256']
    with gzip.open(raw,'rt') as f:rows=[json.loads(line) for line in f]
    val={rd.prompt_key(x['prompt']) for x in rows if x['split']=='val'}
    # Also exclude any normalized prompt from the rating validation set from training.
    val.update(x['group'] for x,_ in rd.read_source('validation'))
    items=defaultdict(list)
    audit=Counter()
    for i,r in enumerate(rows):
        key=rd.prompt_key(r['prompt'])
        a=by[(r['prompt'],r['response_1'])];b=by[(r['prompt'],r['response_2'])]
        if len(a)!=1 or len(b)!=1 or r['response_1']==r['response_2']:
            audit['ambiguous_link']+=1
            continue
        if r['split']=='val':name='validation'
        else:
            assert r['split']=='train'
            if key in val:
                audit['overlap']+=1
                continue
            name='development' if int(key,16)%5 in (0,1) else 'train'
        audit[r['split']+' / '+a[0][0]+' / '+b[0][0]]+=1
        y=[int(1+np.sign(b[0][1]-a[0][1])),int(1+np.sign(r['preference_strength']))]
        items[name].append((dict(uid=i,group=key,prompt=r['prompt'],first=r['response_1'],second=r['response_2']),y))
    seen=set()
    print('links:',audit)
    for name,rows in items.items():
        out=DATA/name;out.mkdir(exist_ok=True,parents=True)
        x,y=zip(*rows)
        y=np.array(y,dtype=np.int64)
        keys={r['group'] for r in x}
        assert seen.isdisjoint(keys)
        seen.update(keys)
        print(name,len(x),len(keys),'contingency',np.bincount(3*y[:,0]+y[:,1],minlength=9).reshape(3,3).tolist())
        if (out/'manifest.json').is_file():
            assert np.array_equal(labels(name)['pair'],y)
            continue
        content=''.join(json.dumps(v,ensure_ascii=False)+'\n' for v in x).encode()
        (out/'inputs.jsonl.gz').write_bytes(gzip.compress(content,mtime=0))
        np.savez_compressed(out/'all.npz',pair=y)
        if name=='train':
            for seed in [11,23,47]:
                rng=Random(626287*seed+319)
                obs=np.array([rng.randrange(2) for _ in x])
                np.savez_compressed(out/f'one_{seed}.npz',one=np.column_stack([obs,y[np.arange(len(obs)),obs]]))
        (out/'manifest.json').write_text(json.dumps({p.name:rd.digest(p) for p in out.iterdir()},indent=2)+'\n')


if __name__=='__main__':prepare()
