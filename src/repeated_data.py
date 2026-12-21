"""Policy-consolidation experiment. Separate deterministic construction from logged training."""
import random,json,gzip,hashlib
from collections import Counter
import numpy as np
import routes as r
ROOT=r.ROOT
DEST=ROOT/'external/repeated-v1'
ARMS=('same','decoy','rename','replay','fresh','separate')
EDITS=('rename','split','sparse','original')
CHECKPOINTS=(0,256,512)


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def policies(dataset,seed):
    groups=json.loads((r.DATA/dataset/'split.json').read_text())['groups']
    out=[]
    for i,group in enumerate(groups):
        rng=random.Random(f'repeated-v1-{dataset}-{seed}-{i}')
        n=len(group)
        a=[j%3 for j in range(n)]
        rng.shuffle(a)
        # Randomize which queue receives the extra member for an unbalanced catalog.
        add=rng.randrange(3)
        a=[(x+add)%3 for x in a]
        offset=rng.choice([1,2])
        rename=[(x+offset)%3 for x in a]
        split=rename.copy()
        for j in range(3):
            cols=[l for l,v in enumerate(a) if v==j]
            for l in rng.sample(cols,2):split[l]=(j-offset)%3
        assert all(x!=y and x!=z for x,y,z in zip(a,rename,split))
        assert Counter(rename)==Counter(split)
        assert all(len({b for x,b in zip(a,split) if x==j})==2 for j in range(3))
        one=rng.randrange(n);two=rng.choice([l for l in range(n) if a[l]!=a[one]])
        sparse=a.copy()
        sparse[one],sparse[two]=sparse[two],sparse[one]
        assert sum(x!=y for x,y in zip(a,sparse))==2
        out.append(dict(deployed=a,rename=rename,split=split,sparse=sparse))
    return out


def editable(x,govern,unused):
    a,b=(govern,unused) if x['role']=='review' else (unused,govern)
    return dict(x,prior=a,active=b)


def blank(x):
    return ('Assign the customer request to queue A, B or C using the usual routing policy.\nService group: '+
          str(x['group'])+'\nCustomer: '+x['text']+'\nRequest type: '+x['role']+'. Reply with one queue letter. Answer:')


def view(x,m,edit):
    if edit=='original':return x
    z=m[x['group']]
    return dict(x,prior=z['deployed'],active=z[edit])


def example(log,arm):
    # The short prompt and its stable label are shared across all arms.
    x=log['input']
    pair=[(blank(x),log['stable'])]
    if arm=='separate':return pair
    y=log['stable'];a=log['deployed'];b=log['decoy']
    if arm=='same':t=editable(x,a,a)
    elif arm=='decoy':t=editable(x,a,b)
    elif arm=='rename':
        perm=log['permutation']
        t=editable(x,[perm[j] for j in a],[perm[j] for j in b])
        y=perm[y]
    elif arm=='fresh':
        t=editable(x,log['other'],b)
        y=log['new_action']
    elif arm=='replay':
        t=x
        y=log['recorded']
    else:raise ValueError(arm)
    return pair+[(r.prompt(t,log['branch'] if arm=='replay' else 1),y)]


def training(dataset,seed,arm):
    src=DEST/dataset/str(seed)
    meta=json.loads((src/'manifest.json').read_text())
    def read(name):
        p=src/name
        assert digest(p)==meta[name]
        with gzip.open(p,'rt') as f:return [json.loads(line) for line in f]
    data=read('stable.jsonl.gz')
    if arm in ('fresh','replay'):
        aux=read(arm+'.jsonl.gz')
        assert len(aux)==len(data)
        for row,y in zip(data,aux):row['new_action' if arm=='fresh' else 'recorded']=y
    return data


def construct(dataset,seed):
    m=policies(dataset,seed)
    src,log=r.read_file(dataset,'train',seed)
    with r.read_gold(src) as gold:z=gold['z']
    ids=random.Random(45547*seed+900001).sample(range(len(log)),8192)
    data=[];fresh=[];replay=[]
    for i in ids:
        x=log[i]
        sample=random.Random(f'repeated-row-{seed}-'+x['uid'])
        a=m[x['group']]['deployed']
        b=[sample.randrange(3) for _ in a];u=[sample.randrange(3) for _ in a]
        perm=[0,1,2];sample.shuffle(perm)
        # Store only the recorded baseline action in this common file.
        obs={k:v for k,v in x.items() if k not in ('logged','D')}
        data.append(dict(input=obs,stable=a[z[i]],deployed=a,decoy=b,other=u,permutation=perm,branch=x['D']))
        fresh.append(u[z[i]])
        replay.append(x['logged'])
        assert x['logged']==r.governing(x,x['D'])[z[i]]
        assert r.governing(editable(x,a,b),1)[z[i]]==a[z[i]]
        assert r.governing(editable(x,u,b),1)[z[i]]==u[z[i]]
        assert perm[a[z[i]]]==r.governing(editable(x,[perm[c] for c in a],[perm[c] for c in b]),1)[z[i]]
    dest=DEST/dataset/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'manifest.json').exists():
        for name,array in [('stable',data),('fresh',fresh),('replay',replay)]:
            raw=''.join(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n' for row in array).encode()
            (dest/(name+'.jsonl.gz')).write_bytes(gzip.compress(raw,mtime=0))
        (dest/'manifest.json').write_text(json.dumps({p.name:digest(p) for p in dest.iterdir()},indent=2)+'\n')
    stable=training(dataset,seed,'same')
    assert stable==data and all('new_action' not in x and 'recorded' not in x for x in stable)
    test,ev=r.read_file(dataset,'test',0)
    assert set(x['input']['uid'] for x in data).isdisjoint(x['uid'] for x in ev)
    print(dataset,seed,len(data),Counter(x['stable'] for x in data),Counter(fresh),Counter(replay))
    for k in ('rename','split','sparse'):
        y,_=evaluation(dataset,seed,k)
        print(k,'changed',int((y[:,0]!=y[:,1]).sum()),len(y))


def evaluation(dataset,seed,edit):
    test,ev=r.read_file(dataset,'test',0)
    m=policies(dataset,seed)
    with r.read_gold(test) as gold:
        z=gold['z']
        if edit=='original':y=gold['pair']
        else:y=np.array([[r.governing(view(x,m,edit),b)[i] for b in [0,1]] for x,i in zip(ev,z)])
    return y,np.array([x['role'] for x in ev])


if __name__=='__main__':
    for d in ('bank','clinc'):
        for s in (11,23,47):construct(d,s)
