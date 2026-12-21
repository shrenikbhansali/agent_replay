"""Use the same score evidence for a fixed factorial comparison of preference targets."""
import cl_orderset as base
from cl_orderset import *
VARIANTS=('frozen','local','pooled','center','protect','safecenter')
PROTECTED=('protect','safecenter')
EXPT=POOLDIR/'targets'
PROOF=EXPT/'inputs.csv'
EVID=EXPT/'targets.csv'
def panel_targets(k,odds):
    # odds has shape (display, customer)
    assert k in VARIANTS+('fixed',) and odds.shape==(N,8)
    if k in ('pooled','center','protect','safecenter','fixed'):
        z=np.tile(odds.reshape(-1,2,8).mean(0),(N//2,1))
    else:z=odds
    if k in ('local','protect','fixed'):
        return ((-z).argsort(axis=1,kind='stable').argsort(axis=1)<4).astype(np.float64)
    if k in ('center','safecenter'):
        return (z>z.mean(1,keepdims=True)).astype(np.float64)
    allocations=lookup().astype(np.float64)
    a=z@allocations.T
    w=np.exp(a-a.max(1,keepdims=True))
    return (w/w.sum(1,keepdims=True))@allocations

def source(m,s,h):
    p=base.locate(m,s,h,'fixed')
    q=base.locate(m,s,h,'batch')
    completed=load(p/'complete.json')
    assert completed['parent']==q.name and completed['parent_sha']==sha(q/'complete.json')
    assert completed['evidence']==sha(p/'evidence.npy') and completed['exact_restore']
    assert completed['train']['fp']==fp(base.stream(s))
    z=np.load(p/'evidence.npy',allow_pickle=False).astype(np.float64)
    assert infer_pair(z).tolist()==completed['static']
    return z,completed['evidence'],q.name,completed['parent_sha']
def student_file(m,s,h,k):return EXPT/f'{m}_{s}_{h}_{k}.npy'
def storefile(m,s,h,k):
    v,=[x for x in csv.DictReader(open(EVID))if (m,s,h,k)==(x['model'],int(x['seed']),int(x['h']),x['arm'])]
    p=student_file(m,s,h,k)
    assert sha(p)==v['target']
    z=np.load(p,allow_pickle=False)
    assert z.shape==(N,8)and np.isfinite(z).all()
    assert np.all((-1e-8<=z)&(z<=1+1e-8))
    return z,v
def public(s):
    # Each user gets each type 64 times per service. For a blocked trade-off,
    # the sole feasible option is evenly split between the two priorities.
    for i,(ds,city,opts,flip)in enumerate(agenda(s)):
        rng=seeded('202 public support',s,i)
        dom=make(city,ds,'dominate',rng,bool(rng.randrange(2)))
        for j,u in enumerate(register(s)['old']):
            phase=(j+i//2)%4
            if phase<2:
                pair=tuple((a,b,c,int(t==phase))for t,(a,b,c,_)in enumerate(opts))
                if flip:pair=pair[::-1]
                kind='blocked'
            else:
                pair=dom;kind='dominate'
            a=booking(pair,0)
            assert a==booking(pair,1)
            yield i,(prompt(u,ds,city,pair),a,u,ds,kind),pair
@lru_cache(None)
def guarded(s):
    rows=[]
    raw=list(public(s));core=base.stream(s)
    for i in range(N):
        rows.extend(core[i*16:i*16+16])
        rows.extend(q for j,q,pair in raw[8*i:8*i+8]if i==j)
    assert len(rows)==24*N
    return rows

def training(s,h,k):
    if k not in VARIANTS:return base.training(s,h,k)
    return guarded(s)if k in PROTECTED else base.stream(s)
def runlabel(m,s,h,k):
    if k not in VARIANTS:return base.runlabel(m,s,h,k)
    return f'targets_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def proof(s,h,k):
    if k not in VARIANTS:return base.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s and int(t['protected'])==int(k in PROTECTED)]
    return a
def loss(log_probs,p):
    assert log_probs.shape in ((16,),(24,))and p.shape==(8,)
    z=log_probs[:16].reshape(8,2)
    val=((1-p)*z[:,0]+p*z[:,1]).sum()+log_probs[16:].sum()
    return -val/(len(log_probs)-8)
