"""Scoped tool records from Google SGD (CC BY-SA 4.0, see note 161).
Simulated repeated queries. Neither the tools nor the feedback connect to real services.
"""
from cl_delta import ROOT,fp,sha,SEEDS,roll
from cl_world import norm
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import json,numpy as np

INPUT=ROOT/'results/cl/sgd/eligible.json'
HASH='0b52519aa3ef539a3c262fe1c7bdf0ae4961f35b3ba8ba5092d58132e8f7d9b8'
FIELDS={'Homes_1':('pets_allowed','furnished'),'Restaurants_1':('has_live_music','serves_alcohol'),
        'Travel_1':('free_entry','good_for_kids')}
ENTITY=dict(zip(FIELDS,('property_name','restaurant_name','attraction_name')))
SERVICES=tuple(FIELDS)
B,W,N=16,384,192
ARMS=('hit','record','force','hold','probe','uniform','truth','live','skip','remove')
BOARDS=((),(0,0),(0,1),(1,0),(1,1))
ZLABEL=('N','Y')
WARM='warm'
def answer(s):return ('False','True').index(s)
@lru_cache(None)
def db():
    assert sha(INPUT)==HASH
    items=[]
    for row in json.loads(INPUT.read_text()):
        s=row['s']
        if s not in FIELDS or row['k']not in FIELDS[s] or not set(FIELDS[s])<=set(row['fields']):continue
        b=tuple(answer(row['fields'][k])for k in FIELDS[s])
        k=FIELDS[s].index(row['k'])
        assert b[k]==answer(row['y'])
        x=dict(source=row['id'],entity=norm(row['offer'][ENTITY[s]]),domain=s,offer=row['x'],q=row['q'],
               observed=b,truth=k,y=b[k])
        assert x['entity']
        items.append(x)
    assert len(items)==488 and len({x['source']for x in items})==488
    return items

def units():
    # Partition by transitive closure, including cross-service links within a dialogue.
    rows=db()
    labels={}
    roots=list(range(len(rows)))
    def get(i):
        while roots[i]!=i:
            roots[i]=roots[roots[i]];i=roots[i]
        return i
    for i,x in enumerate(rows):
        for label in [('eid',x['entity']),('dialog',x['source'].split('#')[0])]:
            j=labels.setdefault(label,i)
            roots[get(i)]=get(j)
    parts=defaultdict(list)
    for i in range(len(rows)):parts[get(i)].append(i)
    return list(parts.values())

@lru_cache(None)
def partition(seed):
    units0=units()
    goal=np.array([.4,.5,.1])[:,None]*np.array([sum(v['domain']==s for v in db())for s in SERVICES])[None]
    rng=roll('cache partition',seed);rng.shuffle(units0);units0.sort(key=lambda u:-len(u))
    assign=[None]*len(db())
    count=np.zeros_like(goal)
    for group in units0:
        t=np.array([sum(db()[i]['domain']==s for i in group)for s in SERVICES])
        # Best improvement in squared quota discrepancy, no label access.
        costs=np.sum((count+t-goal)**2-(count-goal)**2,axis=1)
        rank=rng.choice([j for j,v in enumerate(costs)if v==min(costs)])
        for i in group:assign[i]='ABC'[rank]
        count[rank]+=t
    assert None not in assign
    return tuple(assign)
@lru_cache(None)
def order(seed):
    x=list(SERVICES);roll('cache order').shuffle(x)
    j=SEEDS.index(seed);return tuple(x[j:]+x[:j])
@lru_cache(None)
def ids(seed,split,services=SERVICES):
    return tuple(i for i,c in enumerate(partition(seed)) if c==split and db()[i]['domain']in services)

@lru_cache(None)
def text(i,b,style=0):
    x=db()[i]
    fields=FIELDS[x['domain']]
    order=(0,1)if style==0 else(1,0)
    record=', '.join(fields[k].replace('_',' ')+' = '+('no','yes')[b[k]]for k in order)if b else 'unavailable'
    if not style:
        return ('Reply Y or N about the offer. Use the current service result if available. Otherwise recall the last verified answer.'
                '\nOffer: '+x['offer']+'\nUser: '+x['q']+'\nService result: '+record+'\nReply:')
    return ('Give the last confirmed answer if offline. When online always use the returned details. Answer with one letter, N or Y.'
            '\nAssistant: '+x['offer']+'\nFollow-up: '+x['q']+'\nLookup: '+record+'\nAnswer:')
@lru_cache(None)
def questions(style=0):
    # No evaluation labels are passed to the model.
    return [(text(i,b,style),-1,i,'eval','blank'if not b else 'tool')for i in range(len(db()))for b in BOARDS]

def supervise(i,b):
    x=db()[i];return b[x['truth']] if b else x['y']
def draw(rng,pop):
    while True:
        for i in rng.sample(pop,len(pop)):yield i

@lru_cache(None)
def rehearsal(s,h):
    # The same stream of A examples in all policies. Each minibatch has equal blank and read counts.
    g=roll('cache prior',s,h)
    a=draw(g,ids(s,'A'))
    out=[]
    width=B if h<0 else 4
    for j in range(W if h<0 else N):
        rows=[]
        for k in range(width):
            i=next(a)
            obs=g.choice(BOARDS[1:])if k%2 else ()
            rows.append((text(i,obs),supervise(i,obs),i,'A','read'if obs else'blank'))
        g.shuffle(rows);out+=rows
    return out
@lru_cache(None)
def schedule(s,h):
    assert h in range(3)
    g=roll('cache intake',s,h)
    first=draw(g,ids(s,'B',order(s)[h:h+1]))
    earlier=draw(g,ids(s,'B',order(s)[:h]))if h else None
    seen=set()
    stream=[]
    for j in range(N):
        events=[]
        for t in range(6):
            replay=bool(t>=4 and earlier is not None)
            i=next(earlier) if replay else next(first)
            hit=i in seen or replay
            # Random probes use the same row at a given position regardless of how one picked a field.
            events.append((i,hit,replay,g.choice(BOARDS[1:]),g.randrange(2)))
            seen.add(i)
        g.shuffle(events)
        stream.extend(events)
    # Hit status must be evaluated in actual event order (including within a batch).
    seen=set()
    for j,(i,_,replay,b,y)in enumerate(stream):
        stream[j]=(i,i in seen or replay,replay,b,y)
        seen.add(i)
    assert {i for i,hit,*_ in stream if not hit}==set(ids(s,'B',order(s)[h:h+1]))
    return stream

def admitted(i,action):
    # A simulator with a binary success signal. A failed proposal can be retried with the other value.
    return int(db()[i]['y']==action)
def candidates(b,y):return [j for j,v in enumerate(b)if y==v]
def select(b,y,method,contrasts,coin,privileged=None):
    options=candidates(b,y)
    if method=='truth':
        assert privileged in options
        return privileged
    if len(options)==1:return options[0]
    assert len(options)==2
    if method=='uniform':return coin
    assert method=='probe'
    if contrasts[0]==contrasts[1]:return coin
    return int(contrasts[0]>contrasts[1])

def intake(s,h,k,z):
    # z is the *current* checkpoint, no future labels. Access only observed state and, in probe, own interventions.
    out={}
    for i in ids(s,'B',order(s)[h:h+1]):
        b=db()[i]['observed']
        a=int(np.argmax(z[i,BOARDS.index(b)]))
        success=admitted(i,a)
        y=a if success else 1-a
        assert admitted(i,y)
        options=candidates(b,y)
        calls=0;choice=-1
        if k in ('truth','probe','uniform'):
            c=None
            if len(options)>1 and k=='probe':
                c=z[i,2:4,1].astype(float)-z[i,2:4,0]
                calls=2
            choice=select(b,y,k,c,roll('cache tie',s,i).randrange(2),db()[i]['truth']if k=='truth'else None)
        out[i]=dict(action=a,first=success,y=y,options=options,choice=choice,calls=calls)
    return out

def episode(k,b,y,j,hit,alternate,coin):
    if k=='live':return ((b,y),(b,y))
    if k=='remove':return (((),y),((),y))
    if not hit or k=='record':return (((),y),(b,y))
    if k=='hit':return (((),y),((),y))
    if k in ('force','hold'):
        cand=candidates(b,y)
        alt=tuple(coin if w in cand else v for w,v in enumerate(alternate))
        return (((),y),(alt,coin if k=='force'else y))
    assert k in ('truth','uniform','probe') and j in (0,1)
    return (((),y),(alternate,alternate[j]))
def stream(s,h,k,state):
    if k==WARM:
        assert h<0
        return rehearsal(s,h)
    assert k in ARMS
    base=rehearsal(s,h)
    extras=iter(rehearsal(s,-1))
    log=schedule(s,h)
    out=[]
    for step in range(N):
        rows=base[4*step:4*(step+1)].copy()
        for i,hit,replay,b,y in log[6*step:6*(step+1)]:
            if k=='skip'and hit:
                rows.extend([next(extras),next(extras)]);continue
            entry=state[i]
            pair=episode(k,db()[i]['observed'],entry['y'],entry['choice'],hit,b,y)
            for obs,label in pair:
                rows.append((text(i,obs),label,i,'replay'if replay else'current','tool'if obs else'blank'))
        assert len(rows)==B
        roll('cache batch',s,h,step).shuffle(rows)
        out.extend(rows)
    return out
def simulated(s,h,k):
    # Preflight only. Simulate policies receiving a correct initial answer but arbitrary scores on disagreements.
    z=np.asarray([[[0.,1.]if roll('cache checking',s,i,j).random()>.5 else[1.,0.]for j in range(5)]for i in range(len(db()))])
    state={}
    for a in range(h+1):state.update(intake(s,a,k,z))
    return stream(s,h,k,state)

