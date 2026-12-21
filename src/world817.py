"""Exact ordered-pair retrieval for a family of equally sized memory banks. No assessment answers."""
import sqlite3,sys,os,time,random,functools,collections,itertools
import hold811 as bank
from hold811 import ROOT,Path,hx,sha,put,load,orig,old,design,gen,t,panel,np,PAIRS
OUT=ROOT/'results/program/817'
DOC=ROOT/'notes/817_pre.md'
N=18
SIZE=1<<N
SEED=11817
def pins():
    sig=bank.pins()
    for f in [Path(__file__),DOC,Path(bank.__file__),bank.OUT/'sealed.json',bank.OUT/'ranks.json']:
        sig['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return sig
def layout(mem):
    d={}
    for j in range(3):
        for _,k,a,b in design.plan(j):
            if a==b:continue
            v=6*j+k
            assert v in range(N)and hx(a)not in d and hx(b)not in d
            d[hx(a)]=(1<<v,1<<v);d[hx(b)]=(1<<v,0)
    assert len(d)==36
    info={k:d.get(hx(x['action']),(0,0))for k,x in mem.items()}
    assert collections.Counter(info.values())=={**{z:2 for z in d.values()},(0,0):28}
    return info,d
def member(rule,b):return b&rule[0]==rule[1]
def named(mem,info):
    offers=bank.membership(mem)
    masks={}
    for p,keep in offers.items():
        mask=0
        for k in keep:mask|=info[k][1]
        assert keep==sorted(k for k,z in info.items()if member(z,mask))
        masks[p]=mask
    for p in PAIRS:
        assert masks[p]^masks[bank.reverse(p)]==SIZE-1
    return masks
def walk(order,reg,sim):
    leaves=[]
    def visit(i,mask,val,chosen):
        while len(chosen)<2:
            k=order[i]
            bit,keep=reg[k]
            if bit and not (mask&bit):
                visit(i+1,mask|bit,val|keep,chosen+(k,))
                visit(i+1,mask|bit,val|(keep^bit),chosen)
                return
            if val&bit==keep:chosen=chosen+(k,)
            i+=1
        leaves.append(dict(mask=mask,value=val,keys=list(chosen),score=sim[chosen[0]]))
    visit(0,0,0,())
    assert len(leaves)==len({tuple(v['keys'])for v in leaves})
    return leaves
def count(u,n=N):return 1<<(n-u['mask'].bit_count())
def resolve(leaves,b):
    selected=[k for k in leaves if b&k['mask']==k['value']]
    assert len(selected)==1
    return selected[0]
def test():
    rng=random.Random(SEED)
    n=0
    for r in range(1,9):
        reg={k:(1<<(k//4),int(k%4<2)<<(k//4))for k in range(4*r)}
        reg.update({4*r+i:(0,0)for i in range(3)})
        for z in range(20):
            order=list(reg);rng.shuffle(order)
            leaves=walk(order,reg,dict.fromkeys(reg,0.5))
            assert sum(count(u,r)for u in leaves)==1<<r
            for b in range(1<<r):
                assert resolve(leaves,b)['keys']==[k for k in order if member(reg[k],b)][:2]
                n+=1
    assert n==10200
    print('unit',n,flush=True)
def calibrate(cell,mem):
    freq=collections.defaultdict(lambda:[0,0])
    for k,x in mem.items():
        for leaf in cell[k]:
            assert k not in leaf['keys']
            y=any(mem[w]['action']==x['action']for w in leaf['keys'])
            freq[leaf['score']][int(y)]+=count(leaf)
    n=sum(v[0]for v in freq.values());p=sum(v[1]for v in freq.values())
    assert n+p==100*SIZE
    tp=fp=0;candidates=[(0,0,2.,0,0)]
    for score in sorted(freq,reverse=True):
        a,b=freq[score];tp+=b;fp+=a
        candidates.append((tp*n-fp*p,-tp-fp,score,tp,fp))
    assert tp==p and fp==n
    obj,_,u,tp,fp=max(candidates)if n and p else(candidates[-1]if p else candidates[0])
    return dict(threshold=u,n=n+p,positive=p,tp=tp,fp=fp,balanced=.5+.5*obj/(n*p)if n and p else 1.)
def assemble():
    sig=pins();tic=time.monotonic()
    test()
    mem,asks=bank.available();q={**asks,**{k:x['q']for k,x in mem.items()}}
    reg,actions=layout(mem);masks=named(mem,reg)
    oldrank,z,source=bank.read()
    qvec,docs,fees=bank.vectors();ids=sorted(mem)
    matrix=np.stack([docs[k]for k in ids])
    rng=random.Random(SEED)
    checks=[rng.randrange(SIZE)for _ in range(64)]
    idx={};hist=collections.Counter()
    for k,query in sorted(q.items()):
        sim={v:float(y)for v,y in zip(ids,matrix@qvec[k],strict=True)if v!=k}
        assert all(bank.normal(query)!=bank.normal(mem[y]['q'])for y in sim)
        order=sorted(sim,key=lambda x:(-sim[x],x))
        leaves=walk(order,reg,sim)
        assert sum(count(u)for u in leaves)==SIZE
        for p,b in masks.items():
            u=resolve(leaves,b)
            if k in asks:
                x=oldrank[p]['E'][k]
                assert u['keys']==x['keys']and u['score']==x['similarity']
        for b in checks:
            kept=sorted((u for u in sim if member(reg[u],b)),key=lambda x:(-sim[x],x))
            assert len(kept)==64-int(k in mem and member(reg[k],b))
            assert resolve(leaves,b)['keys']==kept[:2]
        idx[k]=leaves
        hist[len(leaves)]+=1
    rule=calibrate(idx,mem)
    stage={}
    for s,items in [('archive',mem),('evaluation',asks)]:
        stage[s]=dict(n=len(items),leaves=sum(len(idx[k])for k in items),naive=SIZE*len(items),
                 shows=sum(count(u)for k in items for u in idx[k]if u['score']>=rule['threshold']))
    print('families',masks,'costs',stage,'max',max(hist),'calibration',rule,flush=True)
    assert pins()==sig
    OUT.mkdir(exist_ok=False,parents=True)
    print('verified',put(OUT/'sealed.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,source=source,rule=rule,
         stats=stage,hist=dict(hist),named=masks,fees=fees,tests=dict(synthetic=10200,uniform=64*900,old=6*800),
         leaves=put(OUT/'leaves.json',idx),elapsed=time.monotonic()-tic)))
@functools.lru_cache(None)
def read():
    f=OUT/'sealed.json';z=load(f);p=OUT/'leaves.json'
    assert z['pins']==pins()and z['source']==bank.read()[2]and z['leaves']==sha(p)
    mem,asks=bank.available();reg,actions=layout(mem)
    assert z['named']==named(mem,reg)
    idx=load(p)
    assert set(idx)==set(mem)|set(asks)and z['rule']==calibrate(idx,mem)
    for k,choices in idx.items():
        assert sum(count(u)for u in choices)==SIZE
        for x in choices:
            assert len(set(x['keys']))==len(x['keys'])==2 and k not in x['keys']
            assert 0<=x['value']<=x['mask']<SIZE and x['value']&x['mask']==x['value']
            for u in x['keys']:
                bit,v=reg[u];assert bit&x['mask']==bit and bit&x['value']==v
    return idx,z,sha(f)
if __name__=='__main__':
    os.umask(0o077);assemble();print(read()[2])
