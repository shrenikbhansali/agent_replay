"""306. Replay sealed experiments independently in the full text backend before reporting development rewards."""
from shop_world import OUT,ROOT,read,write,sha,reward_api,product,ranked,connect,words
from shop_queries import filename,public_item,FOLDER,METHODS,forms
from shop_action import traces,publication,ingredients
from pathlib import Path
import argparse,csv,time,functools,itertools,sys,os,math
from collections import Counter,defaultdict
import numpy as np
def save(path,rows):
    assert rows and all(set(r)==set(rows[0])for r in rows)
    with path.open('x')as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return sha(path)
def aggregate(cases):
    n=len(cases)
    return dict(n=n,**{k:sum(x[k]for x in cases)/n for k in ('success','reward','actions','empty','rank','has_options','target','inpage','s_1','s_2','s_3','s_4')})
def cases_path(name):return OUT/(name+'_dev.csv')
def open_seq(name,reg,sigs):
    seal=read(publication(name));path=traces(name)
    assert seal['name']==name and sha(path)==seal['trace'] and seal['split']=='dev'and len(reg)==seal['count']
    assert seal['inputs']==sigs
    for p in ingredients():assert seal['source'][p.name]==sha(p)
    assert not cases_path(name).exists()
    seq=read(path)
    assert list(reg)==list(seq)
    print('sealed',name,sha(publication(name)),flush=True)
    return seq
def check(reg,goods,checkset,search):
    # The search texts and first pages only. Re-render inputs from scratch including the numeric upper bound.
    import spacy
    from shop_world import stripped
    nlp=spacy.load('en_core_web_sm',disable=['ner'])
    text=read(FOLDER/'dev_public.json')
    docs=nlp.pipe([stripped(v)for v in text.values()],batch_size=128)
    for (u,t),doc in zip(reg.items(),docs):
        assert t['instruction']==text[u]
        f=forms(doc,text[u])
        assert f==t['forms']
        if u in checkset:
            for mode,z in f.items():assert t['results'][mode]==search(z)
def inspect(actions,u,task,search,lookup,goods):
    first=actions[0]
    assert first[0]=='search' and len(first)==3
    form,q=first[1:]
    assert form in METHODS and task['forms'][form]==q
    keys=search(q)
    assert keys==task['results'][form]
    if not keys:
        assert len(actions)==1
        return None,{},keys,form
    tag,k=actions[1]
    assert tag=='open'and k in keys and actions[-1]==['commit']
    assert len(keys)<=10
    selected={};doc=lookup(k)
    assert doc['asin']==k and public_item(doc)==goods[k]
    for kind,g,o in actions[2:-1]:
        assert kind=='select' and g not in selected
        assert g in doc['options']and o in doc['options'][g]
        selected[g]=o
    assert list(selected)==[k for k,v in doc['options'].items()if v]
    return doc,selected,keys,form
def run(names,full=False):
    tic=time.monotonic()
    reg=read(filename('dev','tasks'));goods=read(filename('dev','items'))
    sigs={k:sha(filename('dev',k))for k in ('items','tasks','metadata')}
    m=read(filename('dev','metadata'))
    assert sigs['items']==m['items']and sigs['tasks']==m['tasks']and len(reg)==678
    data={k:open_seq(k,reg,sigs)for k in names}
    assert len(data)==len(names)
    import tantivy
    idx=tantivy.Index.open(str(FOLDER/'search'))
    engine=idx.searcher()
    assert engine.num_docs==918556
    con=connect(FOLDER)
    @functools.lru_cache(None)
    def lookup(k):return product(con,k)
    @functools.lru_cache(None)
    def search(term):return ranked(idx,engine,term)
    if full:check(reg,goods,set(reg),search)
    decisions={}
    for k,seq in data.items():
        decisions[k]={u:inspect(a,u,reg[u],search,lookup,goods)for u,a in seq.items()}
        print('replayed',k,search.cache_info(),lookup.cache_info(),round(time.monotonic()-tic,1),flush=True)
    # Only after public trajectories have been verified.
    meta=read(FOLDER/'index.json')
    assert sha(FOLDER/'dev_goals.json')==meta['split']['dev']['private']
    labels=read(FOLDER/'dev_goals.json')
    assert list(labels)==list(reg)
    g=reward_api()
    train=read(FOLDER/'train_goals.json')
    bytype={z['query']for z in train.values()}
    byproduct={z['asin']for z in train.values()}
    assert byproduct.isdisjoint(z['asin']for z in labels.values())
    group={k:j for j,k in enumerate(sorted({z['query']for z in labels.values()}))}
    item={k:j for j,k in enumerate(sorted({z['asin']for z in labels.values()}))}
    pool={}
    for name,seq in data.items():
        cases=[]
        for u,(p,sel,ids,form)in decisions[name].items():
            y=labels[u]
            assert y['instruction_text']==reg[u]['instruction']
            sig=(u,p and p['asin'],tuple(sel.items()))
            if sig not in pool:pool[sig]=g.get_reward(p,y,p['price'],sel) if p else 0.
            reward=pool[sig]
            assert 0<=reward<=1.
            cases.append(dict(uid=u,group=group[y['query']],item=item[y['asin']],familiar=int(y['query']in bytype),
                  success=int(reward==1.),reward=reward,actions=len(seq[u]),empty=int(not ids),
                  rank=1+ids.index(p['asin'])if p else 0,has_options=int(bool(y['goal_options'])),
                  target=int(bool(p and p['asin']==y['asin'])),inpage=int(y['asin']in ids),
                  **{'s_'+str(i+1):int(form==f)for i,f in enumerate(METHODS)}))
        row=aggregate(cases)
        row.update(groups=len(group),products=len(item),familiar=sum(z['familiar']for z in cases))
        cases_sig=save(cases_path(name),cases)
        write(OUT/(name+'_audit.json'),dict(cases=cases_sig,code=sha(Path(__file__)),seal=sha(publication(name)),full=full,
            goal=sha(FOLDER/'dev_goals.json'),summary=row,grader=os.environ.get('SLURM_JOB_ID')))
        print('result',name,*[round(row[t],4) for t in ('success','reward','target','inpage','actions','familiar')],len(pool),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--full',action='store_true')
    q=p.parse_args()
    run(q.names,q.full)
