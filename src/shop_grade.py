"""310. Check search responses and rewards in the original engine for all reported training traces."""
import sys,functools,time,os
from pathlib import Path
from shop_world import ROOT,OUT,read,write,sha,product,ranked,connect,reward_api
from shop_eval import inspect,run
from shop_backend import pages,FOLDER
from shop_action import publication
def reports(job):
    d,=[p for p in (ROOT/'runs').glob('fork310_*_'+str(job))if(p/'done.json').is_file()]
    c=read(d/'confirmed.json')
    assert c['job']==str(job) and sha(d/'done.json')==c['run']and c['validator']==sha(ROOT/'src'/'shop_validate.py')
    record=read(d/'done.json')
    for k,v in record['dev'].items():assert sha(publication(k))==v
    return d,c,record
def grade(jobs):
    tic=time.monotonic()
    runs=[reports(x)for x in jobs]
    import tantivy
    idx=tantivy.Index.open(str(FOLDER/'search'))
    engine=idx.searcher()
    assert engine.num_docs==918556
    con=connect(FOLDER)
    @functools.lru_cache(None)
    def lookup(k):return product(con,k)
    @functools.lru_cache(None)
    def search(z):return ranked(idx,engine,z)
    world,goods=pages('train')
    y=read(FOLDER/'train_goals.json')
    assert sha(FOLDER/'train_goals.json')==read(FOLDER/'index.json')['split']['train']['private']
    g=reward_api()
    nlp=g.nlp
    @functools.lru_cache(maxsize=32000)
    def saved(title):return tuple(t for t in nlp(title)if t.pos_ in ('PNOUN','NOUN','PROPN'))
    g.nlp=saved
    names=[]
    try:
        for d,c,m in runs:
            calls=0
            for i,b in enumerate(m['states']):
                path=d/('b'+str(i)+'_actions.json')
                scores=d/('b'+str(i)+'_returns.json')
                assert sha(path)==b['actions']and sha(scores)==b['returns']
                t=read(path);z=read(scores)
                assert list(t)==list(z)==b['ids']
                for u,attempts in t.items():
                    assert 1<=len(attempts)<=5
                    assert world[u]['instruction']==y[u]['instruction_text']
                    assert list(attempts)==list(z[u])
                    for name,actions in attempts.items():
                        p,sel,_,_=inspect(actions,u,world[u],search,lookup,goods)
                        actual=g.get_reward(p,y[u],p['price'],sel)if p else 0.
                        assert actual==z[u][name],(u,name)
                        calls+=1
                print('backend',d.name,i,calls,search.cache_info(),saved.cache_info(),round(time.monotonic()-tic,2),flush=True)
            assert calls==c['calls']
            names.extend(m['dev'])
            write(d/'replay.json',dict(checked=calls,verifier=sha(Path(__file__)),reference=sha(d/'confirmed.json'),
                         process=os.environ.get('SLURM_JOB_ID')))
    finally:g.nlp=nlp
    if names:run(names)
if __name__=='__main__':grade(sys.argv[1:])
