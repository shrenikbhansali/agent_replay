"""Joint consistency on applicable menus plus explicit rejection practice."""
from cl_contract import *
import cl_contract as parent
from cl_alias import assignment
from cl_reopen_check import parse
TYPES=('joint','marginal','duplicate','solo')
PROOF=PLAN/'reject_manifest.csv'
def name(m,s,h,k):return f'reject_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    x,=ROOT.glob(f'runs/{name(m,s,h,k)}_*/complete.json')
    return x.parent
def spec(s,k):
    row,=[z for z in csv.DictReader(open(PROOF))if int(z['seed'])==s and z['arm']==k]
    assert row['logB']==sha(logpath(s))
    if k!='solo':assert row['logA']==sha(logA(s))
    return row
def source_kind(k):return k if k in ('solo','marginal')else'sequence'
def total(k):return 256*size(k)+1024
@lru_cache(None)
def exercises(s,k):
    assert k in TYPES
    w=size(k)
    t,m=parent.exercises(s,source_kind(k))
    assert fp(t)==parent.spec(s,source_kind(k))['train']
    u=t[:128*w];rng=roll('reject practice',fp(load(logpath(s))))
    for i in range(128*w,len(t),w):
        u.extend(t[i:i+w])
        for x,y,j,r,tag in t[i:i+16:4]:
            g,en,live,b=parse(x)
            assert not b and live and tag=='blank'
            for f,mode in [(g^1,'live'),(g,'review')]:
                board=assignment(f,rng)
                if k=='duplicate':mode,board='live',[]
                u.append((request(dict(en=en,g=g),board,mode),y,j,mode,'extra'))
    assert len(u)==total(k)
    return u,m
