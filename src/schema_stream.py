"""Experiment 239, causal policy interface and paired environment simulator."""
import math,json,numpy as np
from schema_public import OUT,read,public,htxt,prompt,texts
from schema_pair import scores,actual
from lesson_cycle import softmax,polar,traverse
from skill_search import ROOT,sha,load,dumpcsv

TRIALS=(239,240,241,242)
MODES=('cycle','reverse','uniform','frozen','greedy')
def randomstream(*x):
    return np.random.default_rng(int(htxt('/'.join(map(str,x)))[:12],16))
def specfile(seed):return OUT/f'stream_{seed}.json'
def interact(fields,goals,order):
    """The environment supplies one column list at a time."""
    steps=[]
    assert sorted(order)==list(range(len(fields)))
    for ix in order:
        row=fields[ix]
        steps.append([int(ix),row])
        if goals[0]in row:return steps
    raise ValueError('missing field')
def make():
    requests=read('fields');cat=read('catalog')
    eligible={}
    for db,x in requests.items():
        y=actual(x,cat[db])
        singles=np.where(y.sum(1)==1)[0]
        if y.shape[1]>=3 and len(singles)>=2:eligible[db]=singles
    dbs=sorted(eligible,key=lambda db:htxt('stream239/'+db))
    assert len(dbs)==118
    for seed in TRIALS:
        idx=seed-239
        # The randomization device logs one real uniform-order episode.
        folds=[]
        for j in range(4):
            data=[]
            for db in dbs[(idx+j)%4::4]:
                x=requests[db]
                n=len(x['actions'])
                g,h=randomstream('request',seed,db).choice(eligible[db],2,replace=False)
                row=dict(db=db,g=int(g),h=int(h))
                if j:
                    order=randomstream('logging',seed,db).permutation(n)
                    pair=[x['tasks'][w]for w in (g,h)]
                    steps=interact(cat[db]['fields'],pair,order)
                    row.update(last=steps[-1][0],rank=len(steps),order=order.tolist())
                data.append(row)
            folds.append(data)
        spec=dict(seed=seed,hold=[v['db']for v in folds[0]],rounds=folds[1:])
        path=specfile(seed)
        if path.is_file():assert load(path)==spec
        else:path.write_text(json.dumps(spec,separators=(',',':')))
        print(seed,[len(f)for f in folds],sum(v['rank']for f in folds[1:]for v in f),sha(path))
    print('coverage',len(set(d for seed in TRIALS for d in load(specfile(seed))['hold'])))
def policy(p,q,mode,seed,db):
    """The acquisition program only sees scores for the two text requests. db is a randomness key."""
    n=len(p)
    if mode=='uniform':return None
    if mode=='greedy':return np.argsort(-p,kind='stable')
    assert mode in ('cycle','reverse','frozen')
    idx=randomstream('ties',seed,db).permutation(n)
    cycle,area=polar(p[idx],q[idx])
    forward=mode!='reverse'
    if area<1.e-12:forward=bool(randomstream('coin',seed,db).integers(2))
    return idx[cycle if forward else cycle[::-1]]

def couple(prog,mode,driver):
    """Experimental sampling only. The sampler never sends a privileged label to the learner."""
    if mode=='uniform':return np.asarray(driver['order'],int)
    if mode=='greedy':return prog
    i=int(np.where(prog==driver['last'])[0][0])
    return traverse(prog,(i+1-driver['rank'])%len(prog),1)

def episode(rec,fields,driver,z,mode,seed):
    db,g,h=[driver[k]for k in ('db','g','h')]
    p,q=softmax(z[[g,h],:])
    circle=policy(p,q,mode,seed,db)
    order=couple(circle,mode,driver)
    names=[rec['tasks'][k]for k in (g,h)]
    steps=interact(fields,names,order)
    if mode!='greedy':
        assert len(steps)==driver['rank']and steps[-1][0]==driver['last']
    return dict(db=db,requests=names,actions=rec['actions'],trace=steps,
               program=circle.tolist()if circle is not None else 'uniform',order=order.tolist())

def pool(log):
    samples=[]
    for episode in log:
        menu=episode['actions']
        for i,label in enumerate(episode['requests']):
            positive=[a for a,row in episode['trace']if label in row]
            assert len(positive)==1 or(len(positive)==0 and i==1)
            seen={a for a,_ in episode['trace']}
            allowed=positive or sorted(set(range(len(menu)))-seen)
            assert len(allowed)>0
            samples.append((label,menu,allowed))
    return samples
def draw(samples,seed,phase,steps=24,bs=8):
    rng=randomstream('replay',seed,phase)
    for _ in range(steps):
        windows=[];allowed=[];end=[]
        for i in rng.integers(len(samples),size=bs):
            g,actions,ok=samples[i]
            k=int(rng.integers(2))
            windows.extend(prompt(g,t,k)for t in actions)
            start=len(windows)-len(actions)
            allowed.append([start+j for j in ok])
            end.append(len(windows))
        mask=np.zeros((bs,len(windows)),bool)
        positive=mask.copy()
        for i,ix in enumerate(allowed):
            mask[i,(0 if i==0 else end[i-1]):end[i]]=True
            positive[i,ix]=True
        assert positive.any(1).all()and mask.sum(0).min()==mask.sum(0).max()==1
        yield windows,mask,positive
if __name__=='__main__':make()
