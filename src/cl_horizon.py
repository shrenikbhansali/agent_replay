"""A synthetic persona's profile and two unmodified natural assistant replies."""
from cl_horizon_count import read,norm,OUT
from cl_delta import ROOT,VIEWS,COHORTS,SEEDS,roll,sha,fp,indicators
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
import numpy as np
HASH='9865a424521a30da5f6a4a0283303e29e6d732a93555eac474fca2d2f6488589'
T,B=384,8
ARMS=('blank','other','confirm','mixed')
def clean(x):
    return ' '.join(str(x).replace('_',' ').split())
def abc(x):
    return x['uid'],x['domain'],x['attribute']
def eligible(x):
    y,z=x['before'],x['after'];o={str(t['value']):t['option']for t in x['options']}
    a,b=o[y],o[z]
    if not all(map(norm,[y,z,a,b]))or norm(a)in norm(b)or norm(b)in norm(a):return
    if norm(b) in norm(x['question']):return
    if len(x['question'])+len(a)+len(b)>1500:return
    others=[v for v,w in o.items()if v not in (y,z)and norm(w)and all(norm(w)not in norm(t)and norm(t)not in norm(w)for t in (a,b))
            and len(x['question'])+len(a)+len(w)<=1500]
    if not others:return
    foil=roll('horizon foil',x['id']).choice(others)
    return dict(identifier=x['id'],message=x['question'],old=a,new=b,foil=o[foil])
@lru_cache(None)
def pool():
    assert sha(OUT)==HASH
    by=defaultdict(list)
    for x in read():by[abc(x)].append(x)
    units=[];counts=Counter()
    for (u,d,q),rows in sorted(by.items()):
        x=rows[0]
        if len({(t['before'],t['after']) for t in rows})>1:
            counts['conflict']+=1;continue
        if norm(x['before'])==norm(x['after']):
            counts['same']+=1;continue
        variants=[r for v in sorted(rows,key=lambda z:z['id'])if(r:=eligible(v))]
        if not variants:counts['no_pair']+=1;continue
        roll('horizon scenario',u,d,q).shuffle(variants)
        first=variants[0];more=None
        prior={norm(first[k])for k in ['old','new','foil']}
        for t in variants[1:]:
            if norm(t['message'])!=norm(first['message'])and prior.isdisjoint(norm(t[k])for k in ['old','new']):
                more=t;break
        units.append(dict(id=len(units),user=u,domain=clean(d.removesuffix('_preferences')),key=clean(q),
                 before=clean(x['before']),after=clean(x['after']),first=first,extra=more))
    users=sorted(set(x['user']for x in units))
    roll('horizon client').shuffle(users)
    for x in units:x['client']='C%03d'%(users.index(x['user'])+1)
    counts['included']=len(units);counts['extra']=sum(x['extra']is not None for x in units)
    return units,counts
@lru_cache(None)
def partition(seed):
    units,_=pool()
    users=defaultdict(set)
    for x in units:users[x['user'].split('/')[0]].add(x['user'])
    old=set()
    for gen,group in sorted(users.items()):
        order=sorted(group)
        roll('horizon users',seed,gen).shuffle(order)
        old.update(order[:len(order)//2])
    return {c:[x for x in units if (x['user']in old)==(c=='old')]for c in COHORTS}
def entry(x,which='after'):
    return x['client']+' | '+x['domain']+' | '+x['key']+' = '+x[which]
@lru_cache(None)
def related(seed,cohort,i):
    x=pool()[0][i]
    rows=[v for v in partition(seed)[cohort]if v['user']!=x['user']]
    same=[t for t in rows if t['domain']==x['domain']or t['key']==x['key']]
    return rows,same
def listgen(x,seed,c,rng):
    rows,same=related(seed,c,x['id'])
    names=set();out=[]
    for j in range(3):
        opts=same if same and j==0 else rows
        y=rng.choice(opts)
        while y['client']in names:y=rng.choice(rows)
        names.add(y['client']);out.append(entry(y))
    loc=rng.randrange(3)
    a=out.copy();a[loc]=entry(x,'before')
    b=out.copy();b[loc]=entry(x)
    return dict(default=[],listed=a,change=b,other=out,review=b)
def dialog(x,h,flipped,spare=False):
    u=h['old'];v=h['foil']if spare else h['new']
    a,b=(v,u)if flipped else (u,v)
    return f"Client: {x['client']}\nTopic: {x['domain']}\nPersonalize for: {x['key']}\nUser: {h['message']}\n\nReply A:\n{a}\n\nReply B:\n{b}"
def plain(x,h,flipped,value):
    return ('Choose the reply that fits the client preference, considering the requested attribute. '
        'Select A or B. Return only the letter.\n'+dialog(x,h,flipped)+
        '\n\nClient preference for '+x['key']+': '+(x[value] if value else 'unspecified'))
def task(x,h,flipped,review,board,spare=False):
    text='Choose the reply that fits the client preference. For current requests use the update for this client and attribute if present, otherwise use the registered preference. For an archive request always use the registered preference. Answer A or B.'
    notes='\n'.join(board)if board else '(none)'
    role='archive'if review else 'current'
    return text+'\n\n'+dialog(x,h,flipped,spare)+'\n\nProfile updates:\n'+notes+'\nRequest: '+role+'. Answer:'
def encode(x,h,flip,w,tag,review=False,spare=False):
    y=int(bool(flip)^(tag=='change'))
    return task(x,h,flip,review,w[tag],spare),y,x['id'],'archive'if review else'current',tag
def stream(seed,k):
    assert k in ('warm',*ARMS)
    d=partition(seed)
    cohort='old' if k=='warm'else 'new'
    order=d[cohort].copy()
    r=roll('horizon series',seed,cohort)
    seq=[]
    while len(seq)<T*B:
        r.shuffle(order);seq+=order
    b=roll('horizon list',seed,cohort)
    log=[]
    for i,x in enumerate(seq[:T*B]):
        j=i%B
        w=listgen(x,seed,'old',b)
        flip=r.randrange(2)
        review=j in (1,7)
        tag='default'if j<3 else 'other' if j<5 else 'review' if review else 'change'
        spare=k not in ('mixed','warm')
        if spare:
            tag='default'if j<3 or k=='blank'else 'listed'if k=='confirm'and j>=5 else'other'
        log.append(encode(x,x['first'],flip,w,tag,review,spare))
    if k=='warm':return log
    replay=stream(seed,'warm')
    roll('horizon replay',seed).shuffle(replay)
    return [t for j in range(0,T*B,B)for t in log[j:j+B]+replay[j:j+B]]
def test(seed,c,mode='first'):
    out=[]
    for x in partition(seed)[c]:
        h=x[mode]
        if not h:continue
        r=roll('horizon eval',seed,c,h['identifier'])
        w=listgen(x,seed,c,r)
        first=r.randrange(2)
        for flip in (first,1-first):
            for tag in VIEWS:
                out.append(encode(x,h,flip,w,tag,tag=='review'))
    return out
def oracle():
    out=[]
    for x in pool()[0]:
        h=x['first'];first=roll('horizon oracle',h['identifier']).randrange(2)
        for flip in (first,1-first):
            for v in ('before','after',''):
                out.append((plain(x,h,flip,v),int(bool(flip)^(v=='after')),x['id'],'current',v))
    return out
def sym(z):
    # Score first order against the reversed order. Resolve exact equality in favor of the first displayed A.
    assert z.ndim==4 and z.shape[1]==2 and z.shape[-1]==2
    return (z[:,0].astype(np.float64)+z[:,1,:,::-1])*.5
def decisions(z,y):
    assert y.shape==z.shape[:-1] and np.array_equal(y[:,0],1-y[:,1])
    one=[indicators(z[:,j],y[:,j])for j in (0,1)]
    return dict(sym=indicators(sym(z),y[:,0]),first=one[0],second=one[1],
                both={k:v&one[1][k]for k,v in one[0].items()})
def evaluate_oracle(z,y):
    assert y.shape==z.shape[:-1] and np.array_equal(y[:,0],1-y[:,1])
    check=[]
    for x,known in [(z[:,0],y[:,0]),(z[:,1],y[:,1]),(sym(z),y[:,0])]:
        pred=x.argmax(-1);ok=pred==known
        check.append(dict(old=ok[:,0],new=ok[:,1],F=ok[:,0]&ok[:,1],blank_old=ok[:,2],swap=pred[:,0]!=pred[:,1],
                          balanced=(ok[:,0].astype(float)+ok[:,1])/2))
    check.append({k:check[0][k]&check[1][k]for k in ['old','new','F','blank_old','swap']})
    return dict(zip(['first','second','sym','both'],check))
