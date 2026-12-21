"""306. In a CPU-only verifier job compile the original scorer on the reachable train terminals."""
import sys,os,time,random,functools
from pathlib import Path
from types import SimpleNamespace
from shop_backend import pages,piece,finish
from shop_world import HOME,OUT,ROOT,read,write,sha,connect,product,reward_api
from shop_queries import filename,FOLDER,public_item
def component(g,p,y):
    assert y['price_upper']>0
    hits=g.get_attribute_reward(p,y)[1]+int(p['price']<=y['price_upper'])
    ty=g.get_type_reward(p,y)['r_type']
    opts=y['goal_options']
    if isinstance(opts,dict):opts=list(opts.items())
    denom=1+len(y['attributes'])+len(opts)
    masks={}
    for group in p['options'].values():
        for v in group:
            mask=0
            for j,o in enumerate(opts):
                if g.get_option_reward([v],[o])[1]:mask|=1<<j
            if mask:masks[v]=mask
    return [ty,hits,denom,masks]
def build(shard):
    os.umask(0o077)
    tic=time.monotonic()
    assert 0<=shard<4
    tasks,goods=pages('train')
    idx=read(FOLDER/'index.json')
    file=FOLDER/'train_goals.json'
    assert sha(file)==idx['split']['train']['private']
    labels=read(file);assert set(labels)==set(tasks)
    g=reward_api()
    mod=g.nlp
    @functools.lru_cache(None)
    def parse(title):
        return tuple(SimpleNamespace(text=t.text,pos_=t.pos_)for t in mod(title) if t.pos_ in ('PNOUN','NOUN','PROPN'))
    g.nlp=parse
    d=connect(FOLDER)
    @functools.lru_cache(None)
    def lookup(k):return product(d,k)
    rng=random.Random(306+shard)
    out={};n=0;checks=0
    for i,u in enumerate(tasks):
        if i%4!=shard:continue
        y=labels[u]
        assert y['instruction_text']==tasks[u]['instruction']
        out[u]={}
        for keys in tasks[u]['results'].values():
            for k in keys:
                if k in out[u]:continue
                n+=1;p=lookup(k)
                assert public_item(p)==goods[k]
                entry=component(g,p,y)
                out[u][k]=entry
                for opt in [{a:rng.choice(b)for a,b in p['options'].items()if b},{}]:
                    score=g.get_reward(p,y,p['price'],opt)
                    assert score==finish(entry,opt)and 0.<=score<=1.
                    checks+=1
        if len(out)%100==0:print('training',shard,len(out),parse.cache_info(),n,checks,round(time.monotonic()-tic,1),flush=True)
    p=piece(shard)
    assert not p.exists()
    info={'digest':write(p,out),'source':sha(Path(__file__)),'backend':sha(ROOT/'src'/'shop_backend.py'),
            'search':sha(filename('train','metadata')),'goal':sha(file),'n':n,'checks':checks,'tasks':len(out)}
    write(p.with_suffix('.status'),info)
    print('finished',shard,n,checks,parse.cache_info(),round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':build(int(sys.argv[1]))
