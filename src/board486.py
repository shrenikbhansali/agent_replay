"""Swap two semantic blocks. Check exact equality of token histograms for every interaction."""
import agent_signals
from board466 import ROOT,sha,read,write,SEEDS,tok
from contextbank import records,DATA
from schoollm import tokenize,batches
from collections import Counter
from pathlib import Path
import os,sys,json,hashlib
OUT=ROOT/'results/program/486';DOC=OUT/'roster.json'
SEP='\n\n'
def files():
    return [Path(__file__),DATA,ROOT/'notes/486_pre.md']+[ROOT/'src'/(p+'.py')for p in ('board466','contextbank','schoollm','refresh','school')]
def load():
    z=read(DOC);assert z['input']=={p.name:sha(p)for p in files()}
    return z
def layouts(prompt):
    history,body=prompt.rsplit('\n\nCurrent task:\n',1)
    intro,rest=body.split('\nSchema:\n',1)
    tables,request=rest.rsplit('\nQuestion: ',1)
    schema='Schema:\n'+tables
    request='Question: '+request
    assert all([history,intro,tables,request])and request.endswith('\nSQL:')
    return [SEP.join([intro,a,b,request])for a,b in [(history,schema),(schema,history)]]
def valid(x,y):return len(x)==len(y) and x!=y and Counter(x)==Counter(y)
def textset():
    rows=records('M')
    pairs=[(u,layouts(q),a)for u,q,a in rows]
    assert len(pairs)==2271
    return {key:[(u,p[j],a)for u,p,a in pairs]for j,key in enumerate('FS')}
def digest(data):
    return hashlib.sha256(json.dumps(data,separators=(',',':')).encode()).hexdigest()
def prepare(tr):
    panels={k:tokenize(tr,z)for k,z in textset().items()}
    bad=[]
    for (u,x,y),(v,q,t)in zip(*panels.values()):
        assert u==v and y==t
        if not valid(x,q):bad.append((u,len(x),len(q),Counter(x)-Counter(q),Counter(q)-Counter(x)))
    assert not bad,(len(bad),bad[:3])
    a,b=[z[0][1]for z in panels.values()]
    assert not valid(a,b[:-1]) and not valid(a,b[:-1]+[-1]) and not valid(a,a)
    return panels
def meta(model,p):
    return {k:dict(n=len(z),inputs=sum(len(x)for u,x,y in z),targets=sum(len(y)for u,x,y in z),
             largest=max(len(x)+len(y)for u,x,y in z),digest=digest(z))for k,z in p.items()}
def main():
    info={}
    for m in ('olmo7','zd'):
        z=prepare(tok(m));info[m]=meta(m,z)
        print(m,info[m],flush=True)
    print('frozen',write(DOC,dict(input={p.name:sha(p)for p in files()},models=info,
          draws={str(k):digest(batches(k,2271,steps=144,batch=16))for k in SEEDS})))
if __name__=='__main__':
    os.umask(0o077);main()
