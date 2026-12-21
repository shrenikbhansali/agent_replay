"""363. Demonstrations strictly from a six-block prefix. Generate a public procedure panel."""
from school import ROOT,HOME,DEST,read,write,sha,hashed,public,corpus,loc,sources
import re,json,random,sys,collections,math,numpy as np
from pathlib import Path
DEST363=HOME/'refresh363'
PROMPTS='DGMX'
BANK=DEST363/'prefix.json'
TASKS=DEST363/'panel.json'
SEED=3631
def inputs():
    return sources()+[ROOT/'notes'/'363_refresh_pre.md',ROOT/'src'/'refresh.py',ROOT/'src'/'drafts.py',
        HOME/'manifest.json',HOME/'prompts.json',loc('7',4,'Ball'),loc('7',4,'audit')]
def normalize(q):return ' '.join(re.findall(r'[\w]+',q.lower()))
def text(q):
    t=normalize(q).split()
    t=['#'if a.isdigit()else a for a in t]
    return set(t+[' '.join(z)for z in zip(t,t[1:])]+[' '.join(z)for z in zip(t,t[1:],t[2:])])
def keys(a,b):
    """Binary normalized features, with rare domain terms downweighted by document frequency."""
    cnt=collections.Counter(t for q in a for t in q)
    ok=sorted(k for k,v in cnt.items()if v>=6)
    d={u:j for j,u in enumerate(ok)}
    def vec(group):
        x=np.zeros((len(group),len(d)),np.float64)
        for i,q in enumerate(group):
            for u in q:
                if u in d:x[i,d[u]]=1+.30*u.count(' ')
        return x/np.maximum(1.,np.linalg.norm(x,axis=1,keepdims=True))
    return vec(b)@vec(a).T
def retrieve(v,source,targets):
    data=v['work']
    gram=keys(*[[text(data[u]['q'])for u in z]for z in (source,targets)])
    assert gram.shape==(len(targets),len(source))
    def choose(u,order):
        forbidden={data[u]['db']}
        chosen=[]
        for i in order:
            w=source[i];db=data[w]['db']
            if db in forbidden or normalize(data[u]['q'])==normalize(data[w]['q']):continue
            chosen.append(w);forbidden.add(db)
            if len(chosen)==3:return chosen
        raise ValueError(u)
    m={};x={}
    for j,u in enumerate(targets):
        m[u]=choose(u,np.argsort(-gram[j],kind='stable'))
        rng=random.Random('363|'+u)
        x[u]=choose(u,rng.sample(range(len(source)),len(source)))
    return m,x
def multiple(qs,base):
    return ('These are solved examples from other databases. Use their patterns, but never use their names unless they occur in the current schema.\n'
        +'\n'.join('Question: '+q+'\nSQL: '+s for q,s in qs)+'\n\nCurrent task:\n'+base)
def create():
    v=public();basis=read(HOME/'prompts.json')
    archive=corpus('7',4,'Ball')
    n=sum(len(r)for r in np.array_split(v['stream'],8)[:6]);initial=set(v['stream'][:n])
    probe=v['stream'][n:];dev=v['dev']
    data=[z for z in archive if z[0]in initial]
    source=[u for u,p,y in data]
    assert n==4311 and len(data)==2271 and len(set(source))==len(source)
    assert sha(loc('7',4,'Ball'))==read(loc('7',4,'audit'))['Ball']
    target=probe+dev
    assert len(target)==len(set(target))and initial.isdisjoint(target)
    m,x=retrieve(v,source,target)
    print('memory',n,len(data),len(probe),len(dev),flush=True)
    pair={u:[v['work'][u]['q'],y]for u,p,y in data}
    def panel(u):
        a=v['work'][u]['actions']
        d=basis[a[1]]
        return dict(D=d,G=basis[a[0]],M=multiple([pair[t]for t in m[u]],d),X=multiple([pair[t]for t in x[u]],d))
    block={u:panel(u)for u in target}
    mark={p.name:sha(p)for p in inputs()}
    a=dict(inputs=mark,cut=n,examples=data)
    b=dict(inputs=mark,cut=n,probe=probe,dev=dev,demos=dict(M=m,X=x),panel=block)
    return a,b
def get(path):
    d=read(path)
    assert d['inputs']=={p.name:sha(p)for p in inputs()}
    return d
def tasks(k):
    d=get(TASKS)
    assert k in PROMPTS and len(k)==1
    return [[u,d['panel'][u][k]]for u in d['probe']+d['dev']]
if __name__=='__main__':
    from transformers import AutoTokenizer
    a,b=create()
    assert not TASKS.exists() and not BANK.exists()
    DEST363.mkdir(exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models'/'olmo1'),trust_remote_code=False,local_files_only=True)
    for k in PROMPTS:
        q=[tok.apply_chat_template([dict(role='user',content=y[k])],tokenize=False,add_generation_prompt=True)for y in b['panel'].values()]
        n=[len(x)for x in tok(q,add_special_tokens=False).input_ids]
        print('templates',k,len(n),sum(n),max(n),flush=True)
        assert max(n)<=4096-160
    print('frozen',write(BANK,a),write(TASKS,b))
