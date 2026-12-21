"""Identify an override by coding the payload of each entry. No labels, prior action or intent required."""
from itertools import product
from pathlib import Path
import numpy as np
import hashlib,json,re
from cl_delta import ACTIONS,VIEWS,ROOT,fp,sha,N
names=('code9','code3','cycle','constant','random9')

def inspect_prompt(text):
    prefix,mid_tail=text.split('\nTemporary assignments:\n',1)
    body,suffix=mid_tail.split('\nCustomer: ',1)
    labels=[];names=[]
    if body!='(none)':
        for line in body.split('\n'):
            k,sep,v=line.rpartition(' -> ')
            assert k and sep and len(v)==1
            names.append(k)
            labels.append(ACTIONS.index(v))
        assert len(set(names))==4==len(labels)
    return prefix+'\nTemporary assignments:\n',names,labels,'\nCustomer: '+suffix
def substitute(chunks,symbols):
    prefix,names,_,suffix=chunks
    assert len(symbols)==len(names)
    body='\n'.join(f'{k} -> {ACTIONS[v]}' for k,v in zip(names,symbols))if names else '(none)'
    return prefix+body+suffix

def tables():
    mat=np.array([[a,b,(a+b)%3,(a+2*b)%3]for a,b in product(range(3),repeat=2)],dtype=np.int8)
    short=np.array([[0,1,0,1],[1,2,2,0],[2,0,1,2]],dtype=np.int8)
    constant=np.tile(np.arange(3,dtype=np.int8)[:,None],(1,4))
    return dict(code9=mat,code3=short,constant=constant)
DESIGN=tables()
def codes(text,kind):
    x=inspect_prompt(text)
    assert x[1] and substitute(x,x[2])==text
    labs=np.array(x[2],dtype=np.int8)
    if kind=='random9':
        rng=np.random.default_rng(int(fp(substitute(x,[0]*4))[:16],16))
        mat=rng.integers(0,3,(9,4),dtype=np.int8)
    elif kind=='cycle':mat=(labs[None,:]+DESIGN['constant'])%3
    else:mat=DESIGN[kind]
    return [substitute(x,c)for c in mat],labs,mat

def softmax(z):
    a=np.exp(z.astype(np.float64)-z.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def decode(mat,prob,hard=False):
    # rows x probes x slots, rows x probes x outputs
    assert mat.ndim==prob.ndim==3 and mat.shape[:2]==prob.shape[:2]
    if hard:
        val=(mat==prob.argmax(-1,keepdims=True)).mean(axis=1)
    else:val=np.take_along_axis(prob,mat,axis=2).mean(axis=1)
    j=val.argmax(-1)
    return np.where(val.max(-1)>2/3,j,-1),val

def find(ds,model,seed,plan='warm',replay=0,prefix='delta'):
    paths=sorted(p.parent for p in ROOT.glob(f'runs/{prefix}_{ds}_{model}_{seed}_{plan}_{replay}_*/complete.json'))
    assert len(paths)==1,(prefix,ds,model,seed,plan,replay,paths)
    return paths[0]
def load(p):
    return json.loads(p.read_text())
def check():
    from cl_delta import probes
    for k in ('code9','code3'):
        t=DESIGN[k].shape[0]
        c=np.concatenate([DESIGN[k],np.broadcast_to(np.arange(3),(t,3))],axis=1).T
        d=(c[None]!=c[:,None]).sum(-1)+100*np.eye(7)
        assert d.min()==2*t//3
        # All patterns including fallback and arbitrary errors within the unique decoding radius.
        if t==9:
            from itertools import combinations
            sets=[()] +[(j,)for j in range(t)]+list(combinations(range(t),2))
        else:sets=[()]
        pred=[];wanted=[]
        for j,clean in enumerate(c):
            for indices in sets:
                for shifts in product([1,2],repeat=len(indices)):
                    v=clean.copy()
                    for a,b in zip(indices,shifts):v[a]=(v[a]+b)%3
                    pred.append(v);wanted.append(j if j<4 else -1)
        arr=np.eye(3)[pred]
        for hard in (True,False):
            x,_=decode(np.broadcast_to(DESIGN[k],(len(pred),t,4)),arr,hard)
            assert np.array_equal(x,wanted)
        print(k,len(wanted),d.min())
    for ds in ('bank','clinc'):
        rows=probes(ds,11,'new',128)
        for a in range(0,len(rows),5):
            for kind in ('code9','code3','random9','constant'):
                x,l,m=codes(rows[a+1][0],kind)
                t,k,n=codes(rows[a+2][0],kind)
                assert x==t and (m==n).all() and (k!=l).sum()==1
                assert all(inspect_prompt(p)[2]==s.tolist() for p,s in zip(x,m))
    print('ALL ADDRESS CHECKS OK')
if __name__=='__main__':check()

