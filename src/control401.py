"""401. Place the learned and fixed operator sets and both scores in the identical harness.
No development grades. Selection uses public executions only."""
from quality398 import cache,folder,feat,np,read,write,sha,ROOT,VALUES
from edits396 import BASE,SETS,index,options,parse,render,execute,partition
from handtrain import frozen,DEST
from hand401 import hand
import collections,itertools,sys,time,json
SCORES=('prefix','hand')
LIB=('learned','fixed')
RANKERS=['prior','frequent']+[k+'_'+s for k,s in itertools.product(LIB,SCORES)]
def destination(a):return a.d/'control401'
def proof(a):
    return {p.name:sha(p)for p in [folder(a)/'learned.json',DEST/'weights.json',DEST/'checked.json',
        a.d/'complete.json',ROOT/'src'/'control401.py',ROOT/'notes'/'401_hand_pre.md']}
def init(s,v,k):
    a=cache(s,v,k)
    z=read(folder(a)/'learned.json')
    assert z['inputs']==a.proof
    b=frozen()
    assert read(DEST/'checked.json')['weights']==sha(DEST/'weights.json')
    a.weights=np.array([z['learned']['prefix']['w'],b['fit']['w']])
    a.dev=a.ids[a.n:]
    a.orig_idx=[a.keys.index(i)for i in BASE]
    a.cut=VALUES['gate']
    a.p=proof(a)
    return a
def propose(a):
    ref=index(a);t=time.monotonic()
    result={};n=collections.Counter()
    for l,u in enumerate(a.dev):
        question=a.w['work'][u]['q']
        body=[a.body[k][u]['sql']for k in BASE]
        obs=a.public['obs'][u]
        meta=[obs['meta'][i]for i in a.orig_idx]
        X=[parse(q)if g[0]=='ok'else None for q,g in zip(body,meta)]
        exclude=set(body)|{render(t)for t in X if t is not None}
        real=options(a,u,ref)
        other={}
        for i,x in enumerate(X):
            for q in hand(x):
                if q not in exclude:other.setdefault(q,i)
        candidates=dict(learned={m['sql']:m['parent']for m in real},fixed=other)
        picks={'prior':[x['sql']for x in real[:4]],'frequent':[x['sql']for x in real if x['dbs']>=2][:4]}
        for label,tab in zip(('prior','frequent'),('edits','often')):
            assert picks[label]==[a.body[k][u]['sql']for k in SETS[tab][3:]if a.body[k][u]['sql']]
        for L,g in candidates.items():
            n[L]+=len(g)
            # No target executions of new programs are available yet. Proxy shape from the parent.
            score={q:a.weights@feat(question,[q,meta[p]])for q,p in g.items()}
            for j,src in enumerate(SCORES):
                picks[L+'_'+src]=sorted(g,key=lambda q:(-round(float(score[q][j]),9),q))[:4]
        assert all(not set(y)&set(body)for y in picks.values())
        result[u]=picks
        if l%300==0:print('candidates',a.s,a.variant,a.k,l,dict(n),round(time.monotonic()-t,2),flush=True)
    return result,dict(n)
def run_candidates(a,picks):
    z={k:{u:a.body[k][u]['sql']for u in a.dev}for k in BASE}
    for label in RANKERS:
        for j in range(4):z[label+str(j)]={u:picks[u][label][j]if j<len(picks[u][label])else None for u in a.dev}
    records,n=execute(dict(a.w,dev=a.dev),z)
    obs={};fp={}
    for u in a.dev:
        m,g=zip(*(records[u][k]for k in z))
        assert all(list(m[j])==a.public['obs'][u]['meta'][i]for j,i in enumerate(a.orig_idx))
        obs[u]=dict(eq=partition(g),meta=[list(t)for t in m])
        fp[u]=list(g)
    print('spent',n,flush=True)
    return z,dict(keys=list(z),tasks=obs,calls=n),fp
def decide(a,picks,z,r):
    keys=list(z)
    arms=[(label,sc,b)for label in RANKERS for sc in SCORES for b in (1,4)if '_'not in label or label.endswith('_'+sc)]
    policies={f'{label}_{sc}_{b}':[]for label,sc,b in arms}
    for i,u in enumerate(a.dev):
        t=r['tasks'][u]
        m=t['meta'];g=t['eq'][1];base=g[:3]
        x=a.result['base']['action'][a.n+i]
        score=np.full((len(keys),2),-np.inf)
        for j,k in enumerate(keys):
            if g[j]>=0:score[j]=a.weights@feat(a.w['work'][u]['q'],[z[k][u],m[j]])
        ref=score[:3].max(0)
        for label,sc,b in arms:
            tag=f'{label}_{sc}_{b}';l=SCORES.index(sc)
            I=[keys.index(label+str(t))for t in range(b)]
            J=[j for j in I if g[j]>=0 and g[j]not in base]
            chosen=x
            if J:
                k=max(J,key=lambda j:score[j,l])
                if score[k,l]>ref[l]+a.cut+1.e-8:chosen=k
            policies[tag].append(dict(send=chosen,pool=I,extra=sum(z[keys[j]][u]is not None for j in I)))
    prior=read(folder(a)/'learned.json')['actions']['prefix_gate']
    assert all(y['send']==j for y,j in zip(policies['prior_prefix_4'],prior))
    return policies
def produce(a):
    p,n=propose(a);q,r,f=run_candidates(a,p)
    picks=decide(a,p,q,r)
    return dict(orders=p,pool=n,obs=r,choices=picks),f
def run(s,v,k):
    a=init(s,v,k);d=destination(a);d.mkdir(exist_ok=True)
    assert not (d/'complete.json').exists()
    start=time.monotonic()
    log,fp=produce(a)
    print('frozen',s,v,k,write(d/'complete.json',dict(inputs=a.p,docs=write(d/'public.json',log),
        comparison=write(d/'signatures.json',fp),elapsed=time.monotonic()-start)),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
