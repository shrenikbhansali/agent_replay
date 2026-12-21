"""Same choices under equally stable but differently named roles."""
from cl_return import *
import cl_return as third
VARIANTS=('traveler','coordinator','both','neither')
PROOF=POOLDIR/'roleplay_hashes.csv'
def with_roles(text,u,v):
    _,_,body=text.split('\n',2)
    prefix='Choose one available option using the usual priorities for this booking. Reply with the exact listing name only.'
    if u:prefix+='\nTraveler: '+u
    if v:prefix+='\nCoordinator: '+v
    return prefix+'\n'+body
@lru_cache(None)
def schedule(s,k):
    assert k in VARIANTS
    base=third.synthetic(s,'steady')
    rows=[]
    for j in range(0,len(base),TOTAL):
        block=base[j:j+TOTAL];anchor=[x[2]for x in block]
        a=anchor.copy();b=anchor.copy()
        seeded('other role',s,j).shuffle(a)
        seeded('other role 2',s,j).shuffle(b)
        left,right={'traveler':(anchor,a),'coordinator':(a,anchor),'both':(anchor,anchor),'neither':(a,b)}[k]
        for (x,y,w,d,t),u,v in zip(block,left,right):
            rows.append((with_roles(x,u,v),y,u,d,t))
    return rows
@lru_cache(None)
def imagined(s):
    """Unseen trade-offs in the 52 cities. Flip the roles and the menu independently."""
    def gist(x):return tuple(sorted(x.splitlines()[-3:-1]))
    used={gist(q[0])for q in third.synthetic(s,'steady')}
    p=simulated(s);cities=fresh(s);out=[]
    for u,d in product(NEW,DOMAIN):
        for j in range(16):
            r=seeded('test roles',s,u,d,j)
            v=r.choice([a for a in NEW if u!=a])
            for _ in range(5000):
                city=r.choice(cities);o=make(city,d,'flex',r,False)
                key=gist(prompt(u,d,city,o))
                if key not in used:break
            else:raise RuntimeError('insufficient novel menus')
            used.add(key)
            for flip in (0,1):
                base=prompt(u,d,city,o[::-1]if flip else o)
                for tag,left,right in [('pair',u,v),('swap',v,u),('t',u,None),('c',None,u)]:
                    out.append(dict(request=with_roles(base,left,right),options=o,
                        view=tag,flip=flip,user=u,partner=v,domain=d,j=j,
                        traveler=p[left or u,d],coordinator=p[right or u,d]))
    return out
def runlabel(m,s,h,k):
    if k not in VARIANTS:return prior.runlabel(m,s,h,k)
    return f'roleplay_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def training(s,h,k):
    return schedule(s,k)if k in VARIANTS else prior.training(s,h,k)
def proof(s,h,k):
    if k not in VARIANTS:return prior.proof(s,h,k)
    a,=[t for t in csv.DictReader(open(PROOF))if int(t['seed'])==s and t['arm']==k]
    return a
