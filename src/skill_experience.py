"""Build sealed training traces from a blocked environment. Never write the hidden map here."""
import json,random
from collections import Counter
from skill_search import *

def export(ep):
    return dict(text=ep.task.initial,steps=[[x.index,sorted(x.visible)]for x in ep.trace])

def restore(obj):
    task=Task.parse(obj['text'])
    t=tuple(Seen(j,task.types[j],frozenset(s),task.ix in s)for j,s in obj['steps'])
    assert len({x.index for x in t})==len(t)>0 and not any(x.hit for x in t[:-1])
    return Episode(task,t)

def draw_pairs(log,mode,seed):
    """Enumerate all binary comparisons supported by the exposed responses."""
    pairs=[]
    for k,e in enumerate(log):
        assigned=e.task.ix
        for i,a in enumerate(e.trace):
            for j,b in enumerate(e.trace):
                if a.loc==b.loc:continue
                if mode=='popular':
                    if len(a.visible)>len(b.visible):pairs.append([assigned,a.loc,b.loc,k,i,j])
                    continue
                for goal in sorted(a.visible-b.visible):
                    if mode=='task'and goal!=assigned:continue
                    if mode=='incidental' and goal==assigned:continue
                    pairs.append([goal,a.loc,b.loc,k,i,j])
    rng=random.Random(seed)
    if mode in ('popular','shuffled'):
        aux=[v[0]for v in pairs]
        rng.shuffle(aux)
        for a,z in zip(pairs,aux):a[0]=z
    return pairs

modes=('task','all','incidental','popular','shuffled')

def logname(n,seed,model):
    return DST/f'traces_{n}_{seed}_{model}.json'
def read_traces(f):
    data=load(f)
    return [restore(v) for v in data['traces']]

def record(n,seed,model):
    key=logname(n,seed,model)
    tr,_=split(rooms(n or None),seed)
    ep=interact(tr,prior(model),seed)
    obj=dict(n=n,seed=seed,model=model,traces=[export(x)for x in ep])
    assert all(restore(v)==x for v,x in zip(obj['traces'],ep))
    if key.is_file():
        assert load(key)==obj
    else:key.write_text(json.dumps(obj,separators=(',',':')))
    print(model,n,seed,len(ep),sum(len(e.trace)for e in ep),'observations',sha(key))
    for mode in modes:
        pairs=draw_pairs(ep,mode,seed)
        for g,p,m,k,i,j in pairs:
            e=ep[k]
            a,b=e.trace[i],e.trace[j]
            assert a.loc==p and b.loc==m and p!=m
            if mode=='popular':assert len(a.visible)>len(b.visible)
            elif mode!='shuffled':assert g in a.visible and g not in b.visible
        print(mode,len(pairs),'episodes',len({v[3]for v in pairs}),'goals',len({v[0]for v in pairs}))

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--n',type=int,default=512)
    cli.add_argument('--seeds',nargs='+',type=int,default=[228])
    cli.add_argument('--models',nargs='+',default=['olmo1','olmo7'])
    a=cli.parse_args()
    for seed in a.seeds:
        for model in a.models:record(a.n,seed,model)

