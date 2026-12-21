"""Build single-observation logs, retaining separate complete labels solely for comparisons."""
import json,csv,gzip,hashlib,random,re,unicodedata
from collections import Counter
import argparse
import numpy as np
from routes import DATA,ROOT,Q,STATES,COLS,governing

EX=ROOT/'external'


def normalize(s):
    return ''.join(v for v in unicodedata.normalize('NFKC',s).casefold() if v.isalnum())


def dataset(name):
    if name=='bank':
        src=EX/'poly/banking_data'
        labels=json.loads((src/'categories.json').read_text())
        random.Random(117617).shuffle(labels)
        groups=[labels[i:i+11] for i in range(0,len(labels),11)]
        raw={}
        for split in ['train','test']:
            with (src/(split+'.csv')).open() as f:raw[split]=[(r['text'],r['category']) for r in csv.DictReader(f)]
    elif name=='clinc':
        src=EX/'clinc/data'
        groups=list(json.loads((src/'domains.json').read_text()).values())
        raw=json.loads((src/'data_full.json').read_text())
    else:raise ValueError(name)
    by={z:(g,i) for g,group in enumerate(groups) for i,z in enumerate(group)}
    assert all(len(group)==COLS[name] for group in groups)
    assert len(by)==len(groups)*COLS[name] and set(by)==set(z for _,z in raw['train'])
    # Retain the training representative in preference to an overlapping test record.
    seen={}
    splits={}
    counts={}
    for split in ['train','test']:
        counts[split]=Counter(total=len(raw[split]))
        data=[]
        for i,(s,z) in enumerate(raw[split]):
            g,j=by[z]
            key=normalize(s)
            if not key:
                counts[split]['empty']+=1
                continue
            if key in seen:
                counts[split]['duplicate_of_'+seen[key][0]]+=1
                counts[split]['conflicting_label']+=int(seen[key][1]!=z)
                continue
            seen[key]=(split,z)
            data.append((i,s,g,j))
        counts[split]['retained']=len(data)
        splits[split]=data
    return groups,splits,counts


def prepare(name,groups,splits,seed,split):
    assert (split=='train')==(seed!=0)
    data=splits[split]
    out=DATA/name/(f'train_{seed}' if seed else 'test')
    if out.exists():
        assert (out/'hashes.json').exists()
        return
    out.mkdir(parents=True,exist_ok=False)
    rng=random.Random(seed*870967+3297335+(name=='bank')*242363)
    d_rng=random.Random(seed*725263+3186843+(name=='bank')*330131)
    items=[];gold=[];latent=[]
    for i,text,gid,z in data:
        catalog=groups[gid]
        pair=[[rng.randrange(Q) for _ in catalog] for _ in (0,1)]
        role=rng.choice(['review','pending','pending','new','new'])
        D=d_rng.randrange(2)
        row=dict(uid=f'{name}-{split}-{i}',text=text,group=gid,role=role,catalog=catalog,
                 prior=pair[0],active=pair[1],D=D)
        y=[governing(row,b)[z] for b in [0,1]]
        row['logged']=y[D]
        assert 'intent' not in row
        items.append(row);gold.append(y);latent.append(z)
    log=(''.join(json.dumps(x,ensure_ascii=False,separators=(',',':'))+'\n' for x in items)).encode()
    (out/'log.jsonl.gz').write_bytes(gzip.compress(log,mtime=0))
    np.savez_compressed(out/'gold.npz',pair=np.array(gold,dtype=np.int64),z=np.array(latent,dtype=np.int64))
    files=['log.jsonl.gz','gold.npz']
    hashes={f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in files}
    (out/'hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    print(out.name,len(items),Counter(x['logged'] for x in items),Counter(x['role'] for x in items),
          'D1',sum(x['D'] for x in items),'changes',sum(a!=b for a,b in gold))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,23,47])
    args=ap.parse_args()
    manifest=json.loads((ROOT/'env/datasets.json').read_text())
    for folder in ['poly','clinc']:
        for f in manifest[folder]['files']:
            assert hashlib.sha256((EX/folder/f['path']).read_bytes()).hexdigest()==f['sha256']
    for name in COLS:
        groups,splits,audit=dataset(name)
        print(name,audit)
        (DATA/name).mkdir(exist_ok=True,parents=True)
        spec=json.dumps(dict(audit=audit,groups=groups),indent=2)+'\n'
        path=DATA/name/'split.json'
        if path.exists():assert path.read_text()==spec
        else:path.write_text(spec)
        prepare(name,groups,splits,0,'test')
        for seed in args.seeds:prepare(name,groups,splits,seed,'train')


if __name__=='__main__':main()
