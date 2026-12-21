"""Select development requests and prepare related, low-overlap and rephrased demonstrations."""
import agent_signals
from prompts414 import ROOT,TASKS,BANK,PLAN,sha,read,write,public,normalize,text,multiple,cached,get
from moresamples import prior,SEEDS
import json,re,sys,hashlib,collections
from pathlib import Path
OUT=ROOT/'results'/'program'/'461'
MAN=OUT/'inputs.json'
CONDITIONS='NLP'
GRIDS='OC'
def h(q):return hashlib.sha256(('461|'+q).encode()).hexdigest()
def sample(v,n):
    by=collections.defaultdict(list)
    for u in v['dev']:by[v['work'][u]['db']].append(u)
    assert len(by)==28
    total=len(v['dev'])-len(by)
    div={db:divmod((n-len(by))*(len(ids)-1),total) for db,ids in by.items()}
    remain=n-len(by)-sum(i for i,r in div.values())
    extra=set(sorted(by,key=lambda db:(-div[db][1],h(db)))[:remain])
    chosen={db:sorted(ids,key=h)[:1+div[db][0]+int(db in extra)]for db,ids in by.items()}
    first=[chosen[db][0]for db in sorted(by,key=h)]
    ids=first+sorted([u for x in chosen.values()for u in x[1:]],key=lambda x:h('rest|'+x))
    assert len(ids)==len(set(ids))==n and set(ids)<=set(v['dev'])
    return ids
def rephrase(q,j):
    if j==0:return q
    commands=('Show me','List','Display','Give me','Show','Return','Find','Provide','Tell me','Report')
    for key in commands:
        if q.lower().startswith(key.lower()+' '):
            verb=[w for w in ('Give me','List','Show me','Return') if w.lower()!=key.lower()][j-1]
            return verb+q[len(key):]
    if q.lower().startswith('how many '):
        tail=q[len('how many '):].rstrip(' ?.')
        m=re.fullmatch(r'(.+?) (are there|are listed|are there in total)',tail,flags=re.I)
        if m:return ('Count the 'if j==1 else 'Give the number of ')+m[1]+'.'
    # Scope preserving re-framing for interrogatives.
    return ('Answer this: 'if j==1 else 'Determine the answer: ')+q
def traits(q):
    return {i for i,w in enumerate((r'\b(count|many|number of|total number)\b',r'\b(maximum|minimum|highest|lowest|most|least|smallest|largest|first|last)\b',r'\b(each|every|per|group|grouped)\b',r'\b(not|no|never|without|except|none)\b',r'\b(order|sorted|descending|ascending|alphabetical)\b',r'\b(average|mean|avg|sum|total)\b',r'\b(more|fewer|less|greater|before|after|than)\b'))if re.search(w,q,re.I)}
def build(v,n,tok):
    p=cached();b=get(TASKS);a=get(BANK)
    assert b['dev']==v['dev']
    ids=sample(v,n); w=v['work']
    bank={u:[w[u]['q'],y]for u,_,y in a['examples']}
    assert set(bank)<=set(v['stream'][:4311]) and len(bank)==2271
    def lengths(t):return list(map(len,tok(t,add_special_tokens=False).input_ids))
    size=dict(zip(bank,lengths(['Question: '+q+'\nSQL: '+s+'\n' for q,s in bank.values()])))
    db={u:p['db']for u,p in w.items()}
    flags={u:traits(w[u]['q'])for u in list(bank)+ids}
    feats={u:text(w[u]['q'])for u in list(bank)+ids}
    N={u:normalize(w[u]['q'])for u in list(bank)+ids}
    selected={};buf=[];stats=[]
    for u in ids:
        near=[b['demos']['M'][u],p['demos'][u]['J'],p['demos'][u]['K']]
        nine=sum(near,[])
        assert len(set(db[t]for t in nine+[u]))==10
        def similarity(a):
            return len(feats[a]&feats[u])/max(1,len(feats[a]|feats[u]))
        avoid={db[u]}
        candidates=[t for t in bank if t not in nine and N[t]!=N[u]and db[t]!=db[u]]
        rank=sorted(candidates,key=lambda t:(similarity(t),t))
        allowed=rank[:len(rank)//3]
        low=[]
        for x in nine:
            t=min((y for y in allowed if db[y]not in avoid),key=lambda y:(
                  abs(size[y]-size[x])+5*len(flags[y]&flags[u]),similarity(y),h(u+'|'+y)))
            avoid.add(db[t])
            low.append(t)
            stats.append([similarity(x),similarity(t),size[t]-size[x],len(flags[t]&flags[u]),len(flags[x]&flags[u])])
        assert len(set(low))==9 and set(low).isdisjoint(nine)
        panels={'N':near,'L':[low[j:j+3]for j in range(0,9,3)],'P':[near[0]]*3}
        rendered={}
        for key,groups in panels.items():
            for j,group in enumerate(groups):
                assert len({db[t]for t in group+[u]})==4
                z=[(rephrase(bank[t][0],j)if key=='P'else bank[t][0],bank[t][1])for t in group]
                prompt=multiple(z,b['panel'][u]['D'])
                rendered[key+str(j)]=prompt
                buf.append(prompt)
        assert rendered['N0']==rendered['P0']==b['panel'][u]['M']
        assert rendered['N1']==p['panel'][u]['J']and rendered['N2']==p['panel'][u]['K']
        selected[u]=dict(db=db[u],q=w[u]['q'],groups=panels,prompts=rendered)
    alln=iter(lengths(buf))
    for obj in selected.values():obj['len']={k:next(alln)for k in obj['prompts']}
    import numpy as np
    z=np.asarray(stats)
    print('near/low lexical, signed and absolute length, trait overlap',z.mean(0),abs(z[:,2]).mean())
    for g in CONDITIONS:
        lens=np.array([r['len'][g+str(i)]for i in range(3)for r in selected.values()])
        print('lengths',g,lens.min(),lens.mean(),lens.max())
        assert lens.max()<3900
    return dict(ids=ids,selected=selected,fields={k:v['fields'][k]for k in sorted(set(db[u]for u in ids))},
        n=n,seed=list(SEEDS),stats=z.mean(0).tolist(),length_mae=float(abs(z[:,2]).mean()))
def proof():
    inputs=[TASKS,BANK,PLAN,ROOT/'notes'/'461_pre.md',ROOT/'src'/'board461.py',ROOT/'results'/'skills'/'spider'/'learn348'/'manifest.json']
    return {p.name:sha(p)for p in inputs}
def load():
    doc=read(MAN)
    assert doc['files']==proof()
    return doc
def run():
    from panelverify import tokenizer
    assert not MAN.exists()
    tok=tokenizer('7')
    v=public()
    d=build(v,256,tok)
    d.update(files=proof(),adapters={})
    for seed in SEEDS:
        for mode in 'DM':
            path,p=prior('7',mode,seed)
            d['adapters'][mode+str(seed)]=dict(folder=path.name,receipt=sha(path/'complete.json'),adapter=p['adapter'])
    print('complete',write(MAN,d))
if __name__=='__main__':run()
