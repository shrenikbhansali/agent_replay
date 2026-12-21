"""A single learner post hoc. The materialized input contains requests and service names only."""
from cl_recovery import *
from cl_catalog import lexical,rank,design_for
from cl_support_cube import normal
from functools import lru_cache
from collections import defaultdict
AFTER=('inverse','hard','prob','lexical','random','synthetic','nonce','greedy','rotation','cad','oracle')
SERVE=('greedy','rotation','cad')
GENERATED=('synthetic','nonce')
PEOPLE=128
EPOCHS=4
STEPS=EPOCHS*PEOPLE*4//B
FEED=ROOT/'results/cl/after_feed'
def feed(ds,s):
    x=load(FEED/f'{ds}_{s}.json')
    assert len(x['items'])==PEOPLE and set(x)=={'items','catalog'}
    assert all(set(i)=={'service','text','suf','pre','uid'} for i in x['items'])
    return x
def nameset(d,ds,s,kind):
    if kind not in GENERATED:return d,None
    keys=d['catalog']
    if kind=='nonce':
        rng=roll('invented names',ds,s)
        keys={g:[''.join(rng.choice('abcdefghijklmnopqrstuvwxy') for _ in range(8))for k in v]for g,v in keys.items()}
    assert all(len(set(v))==len(v) for v in keys.values())
    doc=[];index=[]
    for j,x in enumerate(d['items']):
        g=x['service'];v=keys[g]
        # Cycle in a random order within the service so that all key names occur.
        h=roll('canonical',ds,s,g).sample(range(len(v)),len(v))[sum(q['service']==g for q in doc)%len(v)]
        a=v[h]
        suf='\nCustomer: '+a+'\nCase: live. Route:'
        doc.append(dict(x,text=a,uid=f'generated-{j}',suf=suf))
        index.append(h)
    return dict(items=doc,catalog=keys),np.array(index)
def render(x,keys,idx,ys,role='live'):
    assert role in ('live','review')
    pre=x['pre'];suf=x['suf']
    if role=='review':suf=suf.removesuffix('live. Route:')+'review. Route:'
    return substitute((pre,[keys[j]for j in idx],[],suf),ys)
def question(q,uid,kind):return q,0,uid,'query',kind
def blanks(d):
    return [question(render(x,[],[],[]),x['uid'],'blank') for x in d['items']]
def inspect_all(d,a):
    return [question(render(x,d['catalog'][x['service']],v,z),x['uid'],'panel')
            for x,p in zip(d['items'],a['panels'],strict=True)for v in p for z in DESIGN['code3']]
def pool(w,a):
    order=a['order'];p=a['panels']
    n,m=order.shape
    assert np.isfinite(w).all() and w.shape==(n*p.shape[1],4)
    row=np.arange(n)[:,None,None]
    out=np.zeros((n,m));counts=np.zeros_like(out)
    np.add.at(out,(row,p),w.reshape(p.shape))
    np.add.at(counts,(row,p),1)
    assert counts.min()==1 and counts.max()<=2
    return out/counts
def aggregate(z,d,a):
    order=a['order']
    raw=z.reshape(-1,3,3)
    vals={'inverse':raw,'hard':np.eye(3)[raw.argmax(2)],'prob':softmax(raw)}
    scores={k:pool(estimate('code3',x),a)for k,x in vals.items()}
    scores.update(lexical=lexical(d))
    # Make mathematically tied discrete outcomes tie under floating point inversion.
    chosen={k:rank(y.round(10),order)for k,y in scores.items()}
    chosen['random']=order[:,0]
    assert all(v.shape==(PEOPLE,)for v in chosen.values())
    return chosen,scores
def schedule(ds,s,d,key,usual):
    assert len(key)==len(usual)==len(d['items'])==PEOPLE
    r=roll('repair',ds,s)
    episode=[]
    for e in range(EPOCHS):
        todo=[]
        for i,x in enumerate(d['items']):
            y=int(usual[i]);j=int(key[i]);v=d['catalog'][x['service']]
            assert 0<=j<len(v)and y in range(3)
            others=r.sample([k for k in range(len(v))if k!=j],4)
            pos=r.randrange(4)
            shown=others.copy();shown[pos]=j
            values=[r.randrange(3)for _ in range(4)]
            uid=x['uid']
            todo.append((render(x,v,[],[]),y,uid,'live','blank'))
            for step in (1,2):
                old=values.copy();z=(y+step)%3;old[pos]=z
                todo.append((render(x,v,shown,old),z,uid,'live','changed'))
            if e%2:
                old[pos]=(y+r.randrange(1,3))%3
                todo.append((render(x,v,shown,old,'review'),y,uid,'review','review'))
            else:
                r.randrange(1,3)
                todo.append((render(x,v,others,values),y,uid,'live','other'))
        r.shuffle(todo)
        episode.extend(todo)
    return episode
def choices(d,a,c,k,ds,s,oracle=None):
    if k in GENERATED:
        spec,keys=nameset(d,ds,s,k)
        return schedule(ds,s,spec,keys,c[k].argmax(-1))
    if k=='oracle':key=oracle
    elif k=='random':key=a['order'][:,0]
    elif k=='lexical':key=rank(lexical(d).round(10),a['order'])
    else:
        u,_=aggregate(c['panels'],d,a)
        key=u['inverse'if k in SERVE else k]
    return schedule(ds,s,d,key,c['blank'].argmax(1))
def additional(rows):
    # One reusable query per distinct live prompt, plus its two rotations.
    valid={t[0]:t[2]for t in rows if t[-1]in ('changed','other')}
    return [question(substitute(chunk,[(v+i)%3 for v in chunk[2]]),uid,'rotate')
            for text,uid in valid.items()for chunk in [inspect_prompt(text)]for i in range(3)]
def teach(rows,d,c,k):
    if k not in SERVE:return rows
    uids={t['uid']:j for j,t in enumerate(d['items'])}
    base=c['blank']
    arr=additional(rows)
    direct=c['extra'].reshape(-1,3,3)
    z=direct[:,0]
    if k=='cad':z=2*z-base[[uids[r[2]]for r in arr[::3]]]
    if k=='rotation':z=combine(direct)
    actions={t[0]:int(v)for t,v in zip(arr[::3],z.argmax(-1),strict=True)}
    return [(t,actions.get(t,y),u,g,w)for t,y,u,g,w in rows]
def lessons(ds,s,d,a,c,k,oracle=None):
    rows=choices(d,a,c,k,ds,s,oracle)
    return teach(rows,d,c,k)
def queries(ds,s,d,a,cache):
    tab={'blank':blanks(d),'panels':inspect_all(d,a)}
    for key in GENERATED:tab[key]=blanks(nameset(d,ds,s,key)[0])
    if 'panels'in cache and 'blank'in cache:tab['extra']=additional(choices(d,a,cache,'inverse',ds,s))
    return tab
def needed(k):
    if k in GENERATED:return [k]
    if k in ('oracle','random','lexical'):return ['blank']
    return ['blank','panels']+(['extra']if k in SERVE else [])

