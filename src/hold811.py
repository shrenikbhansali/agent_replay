"""Prepare six actual deployment memories before asking any language model for a prediction."""
import sqlite3,sys,os,collections,math,functools,time
import lookup800 as encode
from lookup800 import ROOT,Path,hx,sha,put,load,orig,np,normal
from delay738 import design,old,panel,t,gen
OUT=ROOT/'results/program/811'
DOC=ROOT/'notes/811_pre.md'
PAIRS=design.PAIRED
RULES=('E','W')
def reverse(v):
    assert v in PAIRS
    return ('X'if v[0]=='Y'else'Y')+v[1]
def pins():
    z=encode.pins()
    for p in [DOC,Path(__file__),Path(encode.__file__),encode.OUT/'sealed.json',encode.OUT/'rank.json',
              *[orig.loc(m)for m in ('olmo1','olmo7')]]:
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def available():
    mem={x['key']:x for x in orig.memory(3)}
    asks={x['key']:x['q']for x in orig.queries(3)if x['key']not in mem}
    assert len(mem)==100 and len(asks)==800 and set(mem).isdisjoint(asks)
    assert len({normal(v)for v in list(asks.values())+[z['q']for z in mem.values()]})==900
    return mem,asks
def membership(mem):
    result={}
    for p in PAIRS:
        ass=design.assignments(p)
        keep={k for k,x in mem.items()if ass.get(hx(x['action']),{}).get('sign',1)==1}
        assert len(ass)==36 and len(keep)==64
        assert len({mem[k]['action']for k in keep})==32
        assert all(k in keep for k,v in mem.items()if v['at']==3)
        for i in (1,2,3):
            for step in design.dispatch(i,p):
                old_half=[(k,b)for k,b in step if k in mem and mem[k]['at']<i]
                assert len(old_half)==8 and sum(b for k,b in old_half)==4
                for k,b in old_half:
                    if hx(mem[k]['action'])in ass:assert b==int(k in keep)
        result[p]=sorted(keep)
    for p in PAIRS:
        x,y=[set(result[u])for u in (p,reverse(p))]
        assert len(x&y)==28 and x|y==set(mem)
    return result
def vectors():
    enc=encode.net()
    cache={};docs={};fees=[]
    for j in range(4):
        bank,req=encode.sources(j)
        query={k:v for k,v in req.items()if k not in cache}
        fresh={x['key']:x['q']for x in bank if x['key']not in docs}
        q,ask=enc(query,'query');p,add=enc(fresh,'passage')
        cache.update(q);docs.update(p)
        fees.append(dict(round=j+1,query=ask,passage=add))
    assert len(cache)==2000 and len(docs)==100
    return cache,docs,fees
def evaluate(q,rows,dots,rule,exclude=None):
    pool=[k for k in rows if k!=exclude]
    assert len(pool)>=2
    if rule=='W':
        words=old.split.vocab(q)
        def score(k):
            u=old.split.vocab(rows[k]['q'])
            return len(words & u)/math.sqrt(len(u)*len(words))
    else:
        assert rule=='E'
        def score(k):return dots[k]
    # No method names, arguments or age enter the ranking.
    vals=sorted(((score(k),k)for k in pool),key=lambda z:(-z[0],z[1]))
    ids=[h for d,h in vals[:2]]
    assert all(normal(rows[k]['q'])!=normal(q)for k in ids)and exclude not in ids
    return dict(keys=ids,similarity=vals[0][0])
def fit(rule,bank,lessons,sim):
    scored=[]
    for k,x in sorted(lessons.items()):
        out=evaluate(x['q'],bank,sim[k],rule,k)
        ok=any(bank[u]['action']==x['action']for u in out['keys'])
        scored.append((out['similarity'],int(ok)))
    n=len(scored);pos=sum(y for x,y in scored);neg=n-pos
    assert n==100 and all(-1.01<=z<=1.01 for z,y in scored)
    candidates=sorted({x for x,y in scored}|{-2.,2.})
    def rates(u):
        tp=sum(y for x,y in scored if x>=u)
        fp=sum(1-y for x,y in scored if x>=u)
        return tp,fp
    def criterion(u):
        tp,fp=rates(u)
        return (tp*neg+(neg-fp)*pos,-tp-fp,u)
    if pos and neg:
        u=max(candidates,key=criterion)
        obj=criterion(u)[0]/(2*pos*neg)
    else:u=-2. if pos else 2.;obj=1.
    tp,fp=rates(u)
    return dict(threshold=u,n=n,pos=pos,tp=tp,fp=fp,balanced=obj,training=hx(scored))
def compile_index():
    sig=pins();tic=time.monotonic()
    rankings,digest=encode.read()
    mem,asks=available()
    members=membership(mem)
    qvec,docs,fees=vectors()
    assert set(docs)==set(mem)
    ids=sorted(mem);matrix=np.stack([docs[k]for k in ids])
    # Reuse a score only for the exact same query and individual retained passage.
    # Projection precedes ranking, calibration and every decision about presenting the results.
    sim={k:{u:float(v)for u,v in zip(ids,matrix@qvec[k],strict=True)}for k in sorted(set(mem)|set(asks))}
    verify=collections.Counter()
    for k in sim:
        q=mem[k]['q']if k in mem else asks[k]
        for rule in RULES:
            oldrank=rankings[3][k][rule]
            now=evaluate(q,mem,sim[k],rule,k)['keys']
            verify[rule+'_count']+=1
            verify[rule+'_different']+=int(now!=oldrank)
    assert verify['W_different']==0 and verify['E_different']==0,dict(verify)
    plans={};decisions={}
    for p in PAIRS:
        bank={k:mem[k]for k in members[p]}
        plans[p]=dict(ids=members[p],bytes=sum(len(docs[k].tobytes())for k in bank),policy={})
        decisions[p]={}
        restricted={k:{h:v[h]for h in bank}for k,v in sim.items()}
        for rule in RULES:
            control=fit(rule,bank,mem,restricted)
            plans[p]['policy'][rule]=control
            intent={}
            for k,q in sorted(asks.items()):
                z=evaluate(q,bank,restricted[k],rule)
                intent[k]=dict(**z,show=int(z['similarity']>=control['threshold']))
            decisions[p][rule]=intent
            print('plan',p,rule,'cal',round(control['balanced'],4),'reads',sum(z['show']for z in intent.values()),flush=True)
    assert sig==pins()
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'sealed.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,trace=digest,fees=fees,
          verified=dict(verify),policies=plans,decisions=put(OUT/'ranks.json',decisions),seconds=time.monotonic()-tic)))
@functools.lru_cache(None)
def read():
    p=OUT/'sealed.json';z=load(p)
    assert z['pins']==pins()and z['trace']==sha(encode.OUT/'sealed.json')and z['decisions']==sha(OUT/'ranks.json')
    choices=load(OUT/'ranks.json')
    mem,ask=available();groups=membership(mem)
    for plan in PAIRS:
        q=z['policies'][plan]
        assert q['ids']==groups[plan]and len(q['ids'])==64
        for rule in RULES:
            u=q['policy'][rule]['threshold']
            assert set(choices[plan][rule])==set(ask)
            for k,x in choices[plan][rule].items():
                assert len(x['keys'])==len(set(x['keys']))==2
                assert set(x['keys'])<=set(q['ids'])and k not in x['keys']
                assert int(x['similarity']>=u)==x['show']
    return choices,z,sha(p)
if __name__=='__main__':
    os.umask(0o077);compile_index();print(read()[2])
