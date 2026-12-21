"""Frozen transfer inputs. Never read BIRD reference answers."""
import agent_signals
from refresh import public,get,BANK,multiple,text,normalize,keys
from drafts import asks
from split462 import TASK,signature
from fetch462 import h,sha,read,write,ROOT,OUT
from moresamples import prior,SEEDS
from pathlib import Path
import numpy as np,os
DOC=OUT/'inputs.json'
def files():
    return [Path(__file__),TASK,BANK,ROOT/'notes/462_design.md',ROOT/'notes/462_catalog.md',ROOT/'notes/462_pre.md',
       *[ROOT/'src'/(k+'.py')for k in ('split462','refresh','drafts','moresamples','fetch462')]]
def load():
    z=read(DOC)
    assert z['sources']=={p.name:sha(p)for p in files()}
    return z
def bank():
    old=public()
    a=get(BANK)
    q=old['work']
    pairs={u:[q[u]['q'],s]for u,p,s in a['examples']}
    assert len(pairs)==2271 and set(pairs)<=set(old['stream'][:4311])
    return pairs,{u:q[u]['db']for u in pairs}
def retrieve(rows,pairs,dbs):
    src=list(pairs);ids=list(rows)
    gram=np.round(keys([text(pairs[u][0])for u in src],[text(rows[k]['q'])for k in ids]),12)
    for i,k in enumerate(ids):
        row=rows[k];skip=set();taken=[];sim=[]
        for j in np.argsort(-gram[i],kind='stable'):
            u=src[j];db=dbs[u]
            if db in skip or normalize(pairs[u][0])==normalize(row['q']):continue
            skip.add(db);taken.append(u);sim.append(float(gram[i,j]))
            if len(taken)==9:break
        assert len(skip)==len(taken)==9
        row['ids']=taken;row['sim']=sim
        for j in range(3):
            row['prompts']['N'+str(j)]=multiple([pairs[u]for u in taken[3*j:3*j+3]],row['prompts']['B'])
def run():
    os.umask(0o077)
    from panelverify import tokenizer
    from sql_write import show
    t=read(TASK)
    assert t['files']==signature()
    pairs,db=bank()
    forbidden={normalize(q)for q,y in pairs.values()}
    rows=t['requests']
    excluded=[k for k,row in rows.items()if normalize(row['q'])in forbidden]
    print('source overlap',len(excluded))
    for k in excluded:del rows[k]
    for k,x in rows.items():
        q=x['q']
        if x['evidence']:q+='\nEvidence: '+x['evidence']
        x['prompts']={'B':list(asks(q,**t['fields'][x['db']]))[1]}
    retrieve(rows,pairs,db)
    tok=tokenizer('7')
    for g in ('B','N0','N1','N2'):
        lens=list(map(len,tok([show(tok,r['prompts'][g])for r in rows.values()],add_special_tokens=False).input_ids))
        for x,l in zip(rows.values(),lens):x.setdefault('size',{})[g]=l
        print(g,len(lens),min(lens),np.mean(lens),max(lens),sum(l>3904 for l in lens),flush=True)
        assert max(lens)<=3904
    sim=np.stack([r['sim']for r in rows.values()])
    print('nearest similarity by rank',sim.mean(0))
    ad={}
    for k in SEEDS:
        for v in 'DM':
            path,p=prior('7',v,k)
            ad[v+str(k)]=dict(folder=path.name,receipt=sha(path/'complete.json'),adapter=p['adapter'])
    ids=list(rows)
    first={};rest=[]
    for u in sorted(ids,key=h):
        if rows[u]['db']in first:rest.append(u)
        else:first[rows[u]['db']]=u
    ids=list(first.values())+rest
    assert set(ids)==set(rows)
    print('done',write(DOC,dict(sources={p.name:sha(p)for p in files()},ids=ids,rows=rows,adapters=ad,excluded=excluded)))
if __name__=='__main__':run()
