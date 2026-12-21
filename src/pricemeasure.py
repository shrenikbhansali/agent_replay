"""388. Offline expected cost on verified, fixed blocks of the learning agent."""
from streameval import args,verified,stage,public,lookup,read,get,full,OUT,sha,write,seal,ROOT,csvfile
import frontier,functools,sys,collections
# Only a few pairs of counts are possible for one panel.
frontier.distance=functools.lru_cache(1024)(frontier.distance)
frontier.expected_cap=functools.lru_cache(1024)(frontier.expected_cap)
def study(s,k):
    a=args(s,'paired',k)
    d,z,audit=verified(a)
    v=public();truth,_=lookup(s,4)
    results=[]
    for t in range(1,a.blocks+1):
        f,r=stage(d,t,z)
        pub=read(f/'public.json')
        obs,fp,c=get(v,pub['ids'],pub['panel'],truth)
        assert obs==pub['panel']and c==pub['calls']
        batch=full(truth,fp,obs,pub['policy'])
        tr=[batch[u]for u in pub['ids']]
        y=[x.x for x in tr]
        slots=[x.g.slot[0]for x in tr]
        rows=frontier.family(y,slots,a.W,a.M,a.alpha)
        base=sum(sum(u[1:])*a.alpha+(1-(len(u)-1)*a.alpha)*u[0]for u in y if len(u))
        results.extend(dict(size=s,seed=k,step=t,raw=base,**r)for r in rows)
        print('priced',s,k,t,round(base,2),*[(r['criterion'],r['nested'],r['C'],r['E'],*[round(r[g],4)for g in
            ['practice','memory','extra','tv','incumbent','divert','lost','recovered','service']])for r in rows if r['scale']==1],flush=True)
    save=OUT/f'cost388_{s}_{k}'
    save.mkdir(exist_ok=True)
    csvfile(save/'prices.csv',results)
    print('frozen',s,k,write(save/'proof.json',dict(source=sha(seal(a)),table=sha(save/'prices.csv'),
        code={p:sha(ROOT/'src'/p)for p in ['pricemeasure.py','frontier.py','rescuebound.py','streameval.py']})))
if __name__=='__main__':study(*sys.argv[1:])
