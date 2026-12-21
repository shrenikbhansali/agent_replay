"""Public preflight. The model, replay and public rule all use the same archive."""
from train448 import *
from panelverify import tokenizer
def dry(s):
    tok=tokenizer(s);h={}
    for k in SEEDS:
        b=load(s,k);m,x=contexts(b);first=None
        for v in ARMS:
            a=opts(s,v,k);r,steps=examples(a,b,x)
            if r:
                z=tokenize(tok,r);rep=[(u,y)for u,p,y in z]
                if first is None:first=(rep,steps)
                assert first==(rep,steps)
                print('checked',s,k,v,len(r),len(steps),max(len(p)+len(y)for u,p,y in z),flush=True)
            calls=tasks(a,b,x)
            assert all(len(W)==6991 for W in calls.values())
            assert {f.name for f in files(s)}>={'lmcore.py','train448.py','448_inside_pre.md'}
        h[str(k)]=b.proof
    print('checked',s,h,flush=True)
if __name__=='__main__':
    for s in SIZES:dry(s)
