"""Fixed disjoint scene folds over the previously unevaluated part of the training split."""
from skill_experience import *
SEEDS=tuple(range(231,237))
def foldscene(scene):
    return int(ghash('study231/fold/'+scene)[:8],16)%6
def partition(univ,s):
    assert s in SEEDS
    fold=s-SEEDS[0]
    test=[x for x in univ if foldscene(x.scene)==fold]
    train=[x for x in univ if foldscene(x.scene)!=fold and not new_target(x.task.name,s)]
    assert not {r.scene for r in train}&{r.scene for r in test}
    return train,test
def source(s,m):return DST/f'fold{s}_{m}.json'
def prepare(univ,s,models):
    tr,te=partition(univ,s)
    n=sum(new_target(r.task.name,s)for r in te)
    print('scope',s,len(tr),len(te),n,len(set(r.scene for r in te)))
    for m in models:
        ep=interact(tr,prior(m),s)
        f=source(s,m)
        d=dict(seed=s,model=m,traces=[export(e)for e in ep])
        assert all(restore(o)==e for o,e in zip(d['traces'],ep))
        if f.exists():assert load(f)==d
        else:f.write_text(json.dumps(d,separators=(',',':')))
        print('wrote',s,m,len(ep),sum(len(e.trace)for e in ep),sum(e.success for e in ep),sha(f))
if __name__=='__main__':
    import sys
    models=sys.argv[1:] or ['olmo1','olmo7']
    u=rooms()
    print('checked',len(u),len(set(r.scene for r in u)))
    inventory=[load(f)for f in sorted((DST/'census').glob('train_*of8*.json'))]
    print('moves',sum(r['moves']for r in inventory),'errors',sum(r['errors']for r in inventory))
    univ=u[512:]
    assert all(r.index>=512 for r in univ)
    for seed in SEEDS:prepare(univ,seed,models)
    test=[r.index for s in SEEDS for r in partition(univ,s)[1]]
    assert sorted(test)==[r.index for r in univ]
    print('unique test',len(test))

