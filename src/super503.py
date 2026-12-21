"""Construct 15-task SuperNI sequential pilots from train-only published prompts."""
import sqlite3,random,sys,collections
from trace499 import ROOT,Path,sha,hx,norm,put,json,os
from check501 import order,data,read,OUT as SRC
from panel500 import encode,target,load
OUT=ROOT/'results/program/503'
MODELS=('olmo1','olmo7')
ORDERS={str(k):order(k)for k in (7,8)}
TASKS=tuple(sorted(ORDERS['7']))
CLASS=('task363','task1687','task875')
IDS=('S','E','K','A','B','R')
SEED=59311
PANEL=OUT/'split.json'
TRAIN=OUT/'training.json'
PROBE=OUT/'probes.json'
HIDDEN=OUT/'hidden.json'
def files():
    return [Path(__file__),ROOT/'src/check501.py',ROOT/'src/trace499.py',ROOT/'src/panel500.py',
        ROOT/'notes/503_pre.md',SRC/'inventory.json',SRC/'actual.json',*(ROOT/f'env/{m}.json' for m in MODELS)]
def pins():return {p.name:sha(p)for p in files()}
def public(f):
    assert f in (PROBE,TRAIN,HIDDEN)
    d=load(PANEL);assert d['pins']==pins()and sha(f)==d[f.name]
    return load(f)
def tok(m):
    from transformers import AutoTokenizer
    assert m in MODELS
    t=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    if t.pad_token_id is None:t.pad_token_id=t.eos_token_id
    return t
def prompt(x):return x['instruction'].rstrip()+'\n\n'+x['input']
def bank(t,rows):
    rng=random.Random(int(hx(['balanced',SEED,t]),16))
    idx=[v['id']for v in rows];u=sorted(idx,key=lambda k:hx(['uniform',SEED,k]))
    counts=collections.defaultdict(list)
    for r in rows:counts[r['answer']].append(r['id'])
    n=int(len(rows)*2/100);assert n==2
    keep=max(1,n//len(counts))
    a=[]
    for ids in counts.values():a.extend(rng.sample(ids,min(keep,len(ids))))
    if len(a)<n:a.extend(rng.sample(sorted(set(idx)-set(a)),n-len(a)))
    assert len(a)==len(set(a))==max(n,len(counts))
    k=sorted(a,key=lambda x:hx(['strict',SEED,x]))[:2]
    e=u[:2]
    d={'S':[],'E':e,'K':k,'A':a,'B':u[:len(a)],'R':[e[i%2] for i in range(len(a))]}
    assert tuple(d)==IDS and set(d['K'])<=set(d['A']) and set(d['R'])==set(d['E'])<=set(d['B'])
    return d
def build():
    ref=load(SRC/'inventory.json')
    assert load(SRC/'actual.json')['ref']==sha(SRC/'inventory.json')
    desc=dict(pins=pins(),orders=ORDERS,counts={},exposure={})
    tks={m:tok(m)for m in MODELS}
    seen={m:set()for m in MODELS};seen['raw']=set()
    train={};hold={};answers={};alloc={}
    for t in TASKS:
        assert sha(data(t))==ref['tasks'][t]['sha']
        xs=sorted(read(t),key=lambda x:hx([SEED,t,x['id']]))
        clean=[x for x in xs if x['output'].strip()]
        ptr=iter(clean);kept=[];reject=0
        while len(kept)<124:
            part=[next(ptr)for _ in range(124-len(kept))]
            rows=[dict(id=x['id'],prompt=prompt(x),answer=x['output'])for x in part]
            q={m:encode(token,rows)for m,token in tks.items()}
            for i,x in enumerate(rows):
                keys={m:tuple(z[i][0])for m,z in q.items()}
                keys['raw']=norm(x['prompt'])
                if any(k in seen[m]for m,k in keys.items()):reject+=1;continue
                for m,k in keys.items():seen[m].add(k)
                kept.append(x)
        train[t]=kept[:100]
        hold[t]=[{k:x[k]for k in ('id','prompt')}for x in kept[100:]]
        answers.update({x['id']:x['answer']for x in kept[100:]})
        alloc[t]=bank(t,train[t])
        stat=desc['counts'][t]=dict(n=len(xs),empty=len(xs)-len(clean),rejected=reject,hx=hx(alloc[t]),
            allocation={k:len(a)for k,a in alloc[t].items()})
        for m,tr in tks.items():
            p=encode(tr,kept);y=target(tr,train[t])
            stat[m]=dict(train=hx([p[:100],y]),probe=hx(p[100:]),questions=sum(len(j)for j,v in p[:100]),
                    outputs=sum(len(j) for j,v in y),truncated=sum(v>1024 for j,v in p[:100]),
                    clip_out=sum(v>512 for j,v in y),clip_probe=sum(v>1024 for j,v in p[100:]))
        print(t,len(alloc[t]['A']),stat[MODELS[1]]['truncated'],stat[MODELS[1]]['clip_probe'],reject,flush=True)
    assert all(len(q)==1860 for q in seen.values()) and len(answers)==360
    assert len(set(x['id']for v in train.values()for x in v)-set(answers))==1500
    for o,v in ORDERS.items():
        desc['exposure'][o]={a:sum(len(alloc[t][a])*(14-j)for j,t in enumerate(v))for a in IDS}
        print(o,desc['exposure'][o],flush=True)
    for f,r in [(TRAIN,train),(PROBE,hold),(HIDDEN,answers)]:desc[f.name]=put(f,r)
    print(put(PANEL,desc))
if __name__=='__main__':
    os.umask(0o077);build()
