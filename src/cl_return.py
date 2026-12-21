"""Practice on a third population. Simulations never need either prior population."""
import cl_newclients as prior
from cl_newclients import *
VARIANTS=('steady','reshuffle')
PROOF=POOLDIR/'return_hashes.csv'
NEW=('Alice','Bob','Charlie','David','Emily','Frank','George','Henry')
def fresh(s):
    included=set().union(*split(s).values())
    return sorted(set(load(FEED))-included)
def simulated(s):
    result={}
    for ds in DOMAIN:
        order=[0,1]*4
        seeded('third client',s,ds).shuffle(order)
        result.update({(u,ds):p for u,p in zip(NEW,order)})
    return result
@lru_cache(None)
def synthetic(s,k):
    assert k in VARIANTS
    cities=fresh(s)
    assert len(cities)==52 and set(NEW).isdisjoint(USERS)
    prefs=simulated(s);raw=[]
    for u,ds in product(NEW,DOMAIN):
        for i in range(192):
            r=seeded('practice menu',s,u,ds,i)
            city=r.choice(cities)
            kind='flex'if i<96 else 'dominate'if i<144 else 'blocked'
            options=make(city,ds,'dominate'if kind=='dominate'else'flex',r,r.randrange(2),-1 if i<144 else i%2)
            raw.append((u,ds,kind,city,options,booking(options,prefs[u,ds])))
    rows=[]
    for epoch in range(REPETITIONS):
        order=raw.copy();seeded('third pass',s,epoch).shuffle(order)
        for j in range(0,len(order),TOTAL):
            block=order[j:j+TOTAL];who=[a[0]for a in block]
            if k=='reshuffle':seeded('third exchange',s,epoch,j).shuffle(who)
            for u,(_,ds,kind,city,opt,y)in zip(who,block):
                rows.append((prompt(u,ds,city,opt),y,u,ds,kind))
    return rows
def training(s,h,k):
    return synthetic(s,k)if k in VARIANTS else prior.training(s,h,k)
def runlabel(m,s,h,k):
    if k not in VARIANTS:return prior.runlabel(m,s,h,k)
    return f'return_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def proof(s,h,k):
    if k not in VARIANTS:return prior.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s and t['arm']==k]
    return a
