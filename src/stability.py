"""Planning data for study 76. No reference outcomes."""
from migration import *
DECISION=ROOT/'notes/76_stability_pre.md'
VARIANTS=['A','B','C']
WORK=ROOT/'external/stability-v2'
PROOF=WORK/'locked.json'
FILES=['stability.py','stability_worker.py','migration_repeat.py','migration_worker.py','migration.py','migration_schedule.py','sent.py','lmcore.py']
SEED2=760154

def config(v):
    if v not in VARIANTS:raise ValueError(v)
    return ('sdpa' if v=='C' else 'eager','h200' if v=='B' else 'h100')


def ids(v,side,t,part):
    assert v in VARIANTS and t in (2,3) and side in (0,1,2)
    n=SIZES[t]
    a=np.random.default_rng([SEED2,t,side]).permutation(n) if v=='B' else np.arange(n)
    if side==0:
        assert part==0
        return a
    assert part in (0,1)
    # Contiguous boundaries at multiples of 32 avoid changing co-batches.
    offset=32*((n+63)//64)
    return a[:offset] if part==0 else a[offset:]


def runkey(v,side,part):
    return f'repeats_{v}_{side}_{part}'


def parts():
    return [(v,s,p) for s,p in ((2,0),(2,1),(1,0),(1,1),(0,0)) for v in VARIANTS]


def signature():
    for line in DECISION.read_text().splitlines():
        s=line.split()
        if len(s)==2 and len(s[0])==64:
            assert digest(ROOT/s[1])==s[0],s
    return dict(decision=digest(DECISION),launch=digest(plan('screen')),commit=digest(plan('verify')),
            code={f:digest(ROOT/'src'/f) for f in FILES},
            order={f'{runkey(*k)}_{t}':sha(ids(k[0],k[1],t,k[2])) for k in parts() for t in [2,3]})


def validate(sig):
    assert digest(PROOF)==sig
    info=load(PROOF)
    assert {k:v for k,v in info.items() if k!='utc'}==signature()
    return info


if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    print(stamp(PROOF,signature()))
