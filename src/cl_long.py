"""A stream of arriving services with a fixed rehearsal budget and optional synthesized changes."""
from cl_delta import *
import cl_catalog as cat
import cl_pair as pair
from collections import defaultdict
from itertools import product

P=192
T=4
ORD=('forward','reverse')
READ=('frozen','latest','keepfrozen','keeplatest')
SYN=(*READ,'overlap','chance','repeat')
RETAIN=('keepfrozen','keeplatest','overlap','chance','repeat')
BASE=('blank','other','mixed','sparse','none','onlyA')
METHODS=BASE+SYN
assert len(METHODS)==13 and pair.M==T
def sequence(ds,s,order):
    assert order in ORD
    ids=[v['group']for v in policy(ds,s)if v['cohort']=='new']
    roll('serial order',ds,s).shuffle(ids)
    return ids if order=='forward'else ids[::-1]

def incoming(ds,s,service,method):
    assert method in METHODS
    people=[x for x in data(ds,s,'new','train')if x[2]['group']==service]
    assert people
    deck=[]
    rng=roll('serial people',ds,s,service)
    while len(deck)<P*B:
        rng.shuffle(people)
        deck+=people
    live_candidates=[k for k in range(P*B)if k%B in (8,9,10,12,13,14)]
    occasional=set(roll('serial sparse',ds,s,service).sample(live_candidates,16))
    r=roll('serial lists',ds,s,service)
    rows=[]
    for i,x in enumerate(deck[:P*B]):
        w=worlds(x,r)
        j=i%B
        role='review'if j in (3,7,11,15)else'live'
        v='default' if j<8 else 'other'
        if method=='blank':v='default'
        if method=='mixed'and j>=12:v='change'if j!=15 else 'review'
        if method=='sparse'and i in occasional:v='change'
        key=w[v]
        y=act(x,role,key)
        assert (y!=default(x))==(v=='change')
        rows.append((prompt(x,role,key),y,x[0],role,v))
    return rows

def parse_log(ds,s,service,log):
    # Resolve every unit from the surface string alone, within the single incoming log.
    observed=defaultdict(set);blocked=defaultdict(set)
    allcards=defaultdict(list);examples={};labels=set()
    service_name=None
    for i,(text,y,*_) in enumerate(log):
        pre,g,keys,values,q,role,suf=cat.parse(text)
        tag=cat.normalize(q)
        if service_name is None:service_name=g
        assert g==service_name
        if keys:
            allcards[g].append((keys,values))
            labels.update(keys)
        if role!='live':continue
        if keys:
            blocked[tag].update(k for k,v in zip(keys,values)if v!=y)
        else:
            observed[tag].add(y)
            if tag not in examples:examples[tag]=dict(i=i,y=y,service=g,text=q,pre=pre,suf=suf)
    assert len(labels)>=4
    candidates=[k for k in examples if len(observed[k])==1]
    assert len(candidates)>=P
    units=roll('serial units',ds,s,service).sample(candidates,P)
    cards=sorted(labels)
    req=[dict(examples[k],unit=i)for i,k in enumerate(units)]
    items=[dict(service=x['service'],labels=[x['y']],blocked=[k in blocked[u]for k in cards],
                pre=x['pre'],suf=x['suf'],text=x['text'])for u,x in zip(units,req)]
    data=dict(catalog={service_name:cards},items=items)
    design=cat.design_for(data,ds,s)
    return data,design,req,allcards

def replay_plan(ds,s,order,phase):
    # No arm enters the random seed. The basic histories all use identical sampled indices.
    rng=roll('serial replay',ds,s,order,phase)
    a=rng.sample(range(N*B),P*(8 if phase else 16))
    history=rng.sample(range(phase*P*B),P*8)if phase else []
    generated=rng.sample(range(phase*P*T),P*2)if phase else []
    return a,history,generated

def select(ds,s,method,parsed,panel=None):
    info,design,req,allcards=parsed
    if method in READ:
        assert panel is not None
        choices=pair.choices_for(info,design,panel)
        picks=[r['pair']for r in choices]
    elif method in ('overlap','chance'):
        ok=~np.array([x['blocked']for x in info['items']])
        ok[~ok.any(1)]=True
        score=cat.lexical(info)if method=='overlap'else np.zeros(ok.shape)
        idx=cat.rank(score,design['order'],ok)
        picks=[info['catalog'][x['service']][j]for x,j in zip(req,idx)]
    elif method=='repeat':picks=[None]*P
    else:raise ValueError(method)
    assert len(picks)==P
    return picks

def synth(ds,s,service,method,log,parsed,picks):
    _,_,req,allcards=parsed
    rows=[]
    for j,(k,x)in enumerate(zip(picks,req)):
        original=log[x['i']]
        assert not cat.parse(original[0])[2]
        y=x['y']
        assert original[1]==y
        for u in range(T):
            if method=='repeat':
                rows.append(original)
                continue
            rng=roll('serial insert',ds,s,service,j,u if u<3 else 0)
            for _ in range(1000):
                names,vals=rng.choice(allcards[x['service']])
                if k not in names:break
            else:raise AssertionError
            names=names.copy();vals=vals.copy()
            slot=rng.randrange(4)
            names[slot]=k;vals[slot]=(y+rng.choice((1,2)))%3
            role='live'if u!=3 else 'review'
            val=vals[slot]if u!=3 else y
            tail=x['suf']
            if u==3:
                assert tail.endswith('live. Route:')
                tail=tail[:-len('live. Route:')]+'review. Route:'
            text=cat.substitute((x['pre'],names,[],tail),vals)
            if u==3:assert rows[-3][0][:-len('live. Route:')]+'review. Route:'==text
            rows.append((text,val,original[2],role,'invented'))
    rng=roll('serial shuffle',ds,s,service)
    ix=[rng.sample(range(P),P)for _ in range(T)]
    shuffled=[rows[T*ix[i][j]+i]for j in range(P)for i in rng.sample(range(T),T)]
    return shuffled,rows

def make_step(ds,s,order,phase,method,old,previous,added,arriving,synthetic):
    assert len(old)==N*B and len(previous)==phase*P*B
    assert len(added)==(phase*P*T if method in SYN else 0)
    assert len(arriving)==P*B and len(synthetic)==(P*T if method in SYN else 0)
    a,b,c=replay_plan(ds,s,order,phase)
    if method=='onlyA'and phase:
        remaining=sorted(set(range(len(old)))-set(a))
        extra=roll('only A',ds,s,order,phase).sample(remaining,P*8)
    width=B+(0 if method=='none'else B)+(T if method in SYN else 0)
    joint=[]
    for i in range(P):
        joint+=arriving[B*i:B*(i+1)]
        if method=='none':continue
        m=8 if phase else B
        joint.extend(old[j]for j in a[m*i:m*(i+1)])
        if phase:
            if method=='onlyA':joint.extend(old[j]for j in extra[8*i:8*(i+1)])
            else:
                n=6 if method in RETAIN else 8
                joint.extend(previous[j]for j in b[8*i:8*i+n])
                if n==6:joint.extend(added[j]for j in c[2*i:2*i+2])
        if method in SYN:joint+=synthetic[T*i:T*(i+1)]
    assert len(joint)==width*P
    return joint,width

