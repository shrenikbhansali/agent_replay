"""Preflight 420 from public probe actions, with deliberately invalid responses in some slots."""
from rule420 import *
from work420 import parse,create
from model420 import files,train,tasks,batches,ways,tokenize,SEEDS
from panelverify import tokenizer
def run():
    p=load();assert p==create()
    for s in ('1','7'):
        tok=tokenizer(s)
        assert all(f.exists()for f in files(s))
        signatures=[]
        for v in 'DM':
            z=tokenize(tok,train(p,v));assert len(z)==995
            signatures.append([tuple(y)for u,x,y in z])
        assert signatures[0]==signatures[1]
    test=p['probe'];old=p['feedback']
    plan=dict(p,dev=[])
    body={}
    rng=np.random.default_rng(420)
    for v in 'DM':
        for g,(b,se)in ways(4201).items():
            body[v+'.'+g]={u:[old[u][0]if rng.uniform()<.65 else None,100,18,True]for u in test}
    for u,x in old.items():
        r=p['work'][u]
        assert parse(r,x[0])==x[0]and parse(r,x[0]+'\nBad -> Tool')is None
    choices=choose(plan,body)
    assert len(choices)==16
    print('preflight',len(choices),max(z['fits']['set']['grad']for z in choices.values()))
if __name__=='__main__':run()
