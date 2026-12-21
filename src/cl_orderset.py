"""Aggregate-only supervision on eight returning entities in fresh cities."""
from cl_return import *
VARIANTS=('count','free','fixed','exchange')
PROOF=POOLDIR/'orderset_hashes.csv'
N=256
def lookup():return np.asarray([[int(i in st)for i in range(8)]for st in combinations(range(8),4)],dtype=np.int64)
def permuted(s):
    choices=lookup()
    return choices[[seeded('random aggregate',s,i).randrange(70)for i in range(N)]]
def infer_pair(arr):
    """Raw log probabilities with axes (step, person, cheaper or better)."""
    assert arr.shape==(N,8,2)and np.isfinite(arr).all()
    ll=arr[:,:,1].astype(np.float64)-arr[:,:,0]
    z=ll.reshape(-1,2,8).mean(0)
    rank=(-z).argsort(1,kind='stable').argsort(1)
    return (rank<4).astype(int)
@lru_cache(None)
def agenda(s):
    streams=[];cities=fresh(s)
    assert len(cities)==52
    for d in DOMAIN:
        rng=seeded('aggregate cities',s,d)
        displays=[];seen=set()
        for _ in range(10000):
            city=rng.choice(cities)
            menu=make(city,d,'flex',rng,False)
            if menu in seen:continue
            seen.add(menu);displays.extend([(city,menu,0),(city,menu,1)])
            if len(seen)==64:break
        assert len(displays)==128
        rng.shuffle(displays);streams.append(displays)
    return [(DOMAIN[i%2],*streams[i%2][i//2])for i in range(N)]
@lru_cache(None)
def stream(s):
    rows=[]
    for d,c,m,flip in agenda(s):
        assert m[0][1]<m[1][1]and m[0][2]<m[1][2]and all(o[3]for o in m)
        for u in register(s)['old']:
            x=prompt(u,d,c,m[::-1]if flip else m)
            for entry in m:rows.append((x,entry[0],u,d,'candidate'))
    return rows
def training(s,h,k):
    return stream(s)if k in VARIANTS else prior.training(s,h,k)
def runlabel(m,s,h,k):
    if k not in VARIANTS:return prior.runlabel(m,s,h,k)
    return f'orderset_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def proof(s,h,k):
    if k not in VARIANTS:return prior.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s]
    return a
