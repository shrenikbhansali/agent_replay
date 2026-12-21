"""Controlled histories on the CC BY TravelPlanner reference returns. This is a choice task, not itinerary planning."""
from cl_delta import fp,sha,ROOT,SEEDS,roll
from collections import defaultdict,Counter
from itertools import product,combinations
from functools import lru_cache
import unicodedata,json,csv
import numpy as np
POOLDIR=ROOT/'results/cl/travel_feed'
FEED=POOLDIR/'public.json'
PROOF=POOLDIR/'hashes.csv'
DOMAIN=('restaurant','lodging')
TAGS=('warm','restricted','alternating','agreement','alone','replay')
USERS=('Alex','Blake','Casey','Drew','Evan','Finn','Grace','Harper','Iris','Jack','Kai','Lee','Morgan','Nora','Owen','Parker')
TOTAL=16
N=768
PHASE=('learn','current','cal','test')
COUNT=(72,48,16,32)
VIEWS=('flex','blocked','dominate','raw','cal')
REPETITIONS=4
def clean(t):
    return ' '.join(unicodedata.normalize('NFKC',t).split())
def canonical(t):
    return ''.join(c for c in clean(t).casefold()if c.isalnum())
def load(p):return json.loads(p.read_text())
def seeded(scope,s,*extra):return roll('planner choice',scope,s,*extra)
def available(item):
    return bool(item[3])
def cost(item):
    return item[1]
def rating(item):
    return item[2]
def booking(offers,priority):
    yes=[x for x in offers if available(x)]
    assert yes and priority in (0,1)
    key=(lambda r:(cost(r),-rating(r)))if priority==0 else (lambda r:(-rating(r),cost(r)))
    return min(yes,key=key)[0]
def display(offers,shown=True):
    low=min(map(cost,offers));best=max(map(rating,offers))
    def fmt(x):
        title,price,stars,ready=x
        badges=[]
        if price==low:badges.append('lowest price')
        if stars==best:badges.append('top rated')
        remarks=' | '+', '.join(badges)if badges and shown else ''
        return title+' | $'+format(price,'g')+' | '+format(stars,'.1f')+'/5 | '+('available'if ready else 'unavailable')+remarks
    return '\n'.join(map(fmt,offers))
def prompt(user,domain,city,offers,badges=True):
    return ('Choose one available option using this traveler’s usual priorities. Reply with the exact listing name only.'
            '\nTraveler: '+user+'\nSearch: '+domain+' in '+city+'\n'+display(offers,badges)+'\nSelection:')
@lru_cache(None)
def split(s):
    cities=sorted(load(FEED))
    seeded('city',s).shuffle(cities)
    assert len(cities)>=sum(COUNT)
    starts=np.cumsum([0,*COUNT])
    return {name:cities[i:j]for name,i,j in zip(PHASE,starts,starts[1:])}
@lru_cache(None)
def register(s):
    u=list(USERS);seeded('client',s).shuffle(u)
    return {'old':u[:8],'new':u[8:]}
def policy(s,h):
    assert h in (0,1)
    users=register(s)
    rules={}
    for team,ds in product(('old','new'),DOMAIN):
        choices=[0,1]*4;seeded('private',s,team,ds).shuffle(choices)
        for name,k in zip(users[team],choices):
            rules[name,ds]=k^(h if team=='old'else 0)
    return rules
def paired(options):
    menu={'flex':[],'dominate':[]}
    for a,b in combinations(options,2):
        if a[1]==b[1]or a[2]==b[2]:continue
        low,high=sorted((a,b),key=cost)
        menu['flex'if low[2]<high[2]else 'dominate'].append((low,high))
    return menu
@lru_cache(None)
def pool():
    return {city:{ds:paired(items)for ds,items in venues.items()}for city,venues in load(FEED).items()}
def make(city,ds,kind,r,flip,chosen=-1):
    a,b=r.choice(pool()[city][ds][kind])
    assert a[1]<b[1]and (a[2]<b[2])==(kind=='flex')
    pair=(tuple(a)+(int(chosen!=1),),tuple(b)+(int(chosen!=0),))
    return pair[::-1]if flip else pair
@lru_cache(None)
def cases(s,mode):
    assert mode in ('learn','enroll','restricted','alternating','agreement')
    who='new'if mode=='enroll'else 'old'
    phase='learn'if mode=='learn'else 'current'
    group=mode if mode in ('learn','enroll')else'update'
    result=[]
    for user,ds in product(register(s)[who],DOMAIN):
        for j in range(192):
            r=seeded('episode',s,group,user,ds,j)
            city=r.choice(split(s)[phase])
            flip=r.randrange(2)
            if mode in ('learn','enroll'):
                typ='flex'if j<96 else 'dominate'if j<144 else 'blocked'
                chosen=-1 if j<144 else j%2
            elif mode=='agreement':typ='dominate';chosen=-1
            else:typ='blocked';chosen=0 if mode=='restricted'else j%2
            options=make(city,ds,'dominate'if typ=='dominate'else'flex',r,flip,chosen)
            result.append((user,ds,typ,prompt(user,ds,city,options),options))
    assert len(result)==3072
    return result
def episodes(s,h,mode):
    rules=policy(s,h)
    raw=[(x,booking(options,rules[u,d]),u,d,kind)for u,d,kind,x,options in cases(s,mode)]
    stage=mode if mode in ('learn','enroll')else'returning'
    out=[]
    for passno in range(REPETITIONS):
        trial=raw.copy();seeded('shuffle',s,stage,passno).shuffle(trial)
        out.extend(trial)
    return out
def training(s,h,k):
    assert k in TAGS
    if k=='warm':return episodes(s,h,'learn')
    new=episodes(s,h,'enroll')
    if k=='alone':return new
    other=episodes(s,h,'learn'if k=='replay'else k)
    if k=='replay':seeded('old replay',s).shuffle(other)
    return [row for i in range(0,N*TOTAL,TOTAL)for row in new[i:i+TOTAL]+other[i:i+TOTAL]]
@lru_cache(None)
def block(s,view):
    assert view in VIEWS
    result=[]
    for team in (('old',)if view=='cal'else ('old','new')):
        for user in register(s)[team]:
            for d in DOMAIN:
                cities=split(s)['cal'if view=='cal'else'test']
                for j,city in enumerate(cities if view in ('flex','cal')else cities[:8]):
                    typ='dominate'if view=='dominate'else 'flex'
                    choice=-1 if view!='blocked'else j%2
                    r=seeded('evaluation',s,d,city,typ)
                    group=make(city,d,typ,r,False,choice)
                    assert cost(group[0])<cost(group[1])
                    for flip in (0,1):
                        options=group[::-1]if flip else group
                        result.append(dict(user=user,team=team,domain=d,city=city,pair=j,view=view,flip=flip,options=group,
                            request=prompt(user,d,city,options,view!='raw')))
    return result
def tests(s):
    return [row for view in VIEWS for row in block(s,view)]
def test_fp(s):return fp(tests(s))
def runlabel(m,s,h,k):return f'travelchoice_{m}_{s}_{h}_{k}'
def locate(m,s,h,k):
    f,=ROOT.glob(f'runs/{runlabel(m,s,h,k)}_*/complete.json')
    return f.parent
def proof(s,h,k):
    a,=[t for t in csv.DictReader(open(PROOF))if (int(t['seed']),int(t['history']),t['arm'])==(s,h,k)]
    return a
