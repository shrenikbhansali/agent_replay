"""Randomized within-service assignment and full old exposure. No update supervision for new services."""
from cl_delta import *
from cl_address import inspect_prompt
from collections import defaultdict

def assign(ds,seed,arm):
    assert arm in range(4)
    bits={}
    for p in policy(ds,seed):
        if p['cohort']=='old':continue
        g=p['group']
        r=roll(ds,seed,'factor',g)
        order=[0,1,2,3];r.shuffle(order)
        cells=[order[i%4]^arm for i in range(len(p['labels']))]
        r.shuffle(cells)
        assert min(sum(k%2==a for k in cells)for a in (0,1))>=5
        assert max(Counter(cells).values())-min(Counter(cells).values())==1
        bits[g]=cells
    return bits
def plan(ds,seed,arm):
    bits=assign(ds,seed,arm)
    previous=training(ds,seed,'warm')
    roll(ds,seed,'replay').shuffle(previous)
    episodes=training(ds,seed,'empty')
    pool={x[0]:x for x in data(ds,seed,'new','train')}
    out=[];stats=defaultdict(Counter);rng=roll(ds,seed,'memos')
    for i,(_,gold,uid,role,_)in enumerate(episodes):
        x=pool[uid]
        g=x[2]['group'];z=x[3]
        cells=bits[g]
        hit=(cells[z]//2==1 and i%B>=8)
        counts=stats[x[2]['labels'][z]]
        counts['requests']+=1;counts['board']+=int(hit)
        cand=[a for a,b in enumerate(cells)if b%2 and a!=z]
        chosen=rng.sample(cand,4)
        board=[(j,(x[2]['mapping'][j]+rng.choice([1,2]))%3)for j in chosen]
        if hit:
            for j in chosen:stats[x[2]['labels'][j]]['shown']+=1
        else:board=[]
        assert act(x,role,board)==gold
        out.append((prompt(x,role,board),gold,uid,role,'other'if hit else 'default'))
        if (i+1)%B==0:out.extend(previous[i-B+1:i+1])
    summary={}
    for p in policy(ds,seed):
        if p['cohort']=='new':
            for name,f in zip(p['labels'],bits[p['group']]):
                s=stats[name]
                summary[name]=dict(g=p['group'],x=f//2,k=f%2,requests=s['requests'],exposed=s['board'],shown=s['shown'])
                assert (s['shown']>0)==bool(f%2)and (s['board']>0)==bool(f//2),summary[name]
    return out,summary

def alternate(ds,seed):
    d=data(ds,seed,'new','test')
    r=roll(ds,seed,'new','test')
    r.shuffle(d)
    rows=[]
    rng=roll(ds,seed,'away')
    old=[x for x in policy(ds,seed)if x['cohort']=='old']
    for x in d[:1024]:
        w=worlds(x,r)
        neighbor=rng.choice(old)
        # Extra local indices for off-service display only.
        start=len(x[2]['labels'])
        aug=dict(x[2],labels=x[2]['labels']+neighbor['labels'])
        a=(x[0],x[1],aug,x[3])
        board=[(i+start,(neighbor['mapping'][i]+rng.choice([1,2]))%3)for i in rng.sample(range(len(neighbor['labels'])),4)]
        for k in VIEWS:
            role='review'if k=='review'else'live'
            active=[(j,y)if j==x[3]else board[t]for t,(j,y)in enumerate(w[k])]
            y=act(x,role,w[k])
            assert act(a,role,active)==y
            rows.append((prompt(a,role,active),y,x[0],role,k))
    return rows
def labels(ds,seed):
    return {x[0]:x[2]['labels'][x[3]]for x in data(ds,seed,'new','test')}
def check(ds,seed):
    ref=stream(ds,seed,'other',B)
    actual=probes(ds,seed,'new')
    alt=alternate(ds,seed)
    assert [r[1:]for r in alt]==[r[1:]for r in actual]
    assert alt[::5]==actual[::5]
    treatments=defaultdict(list)
    people={x[0]:x[2]['labels'][x[3]]for x in data(ds,seed,'new','train')}
    for a in range(4):
        rows,summary=plan(ds,seed,a)
        assert len(rows)==len(ref)==N*2*B
        for u,v in summary.items():treatments[u].append(2*v['x']+v['k'])
        for i,(x,y)in enumerate(zip(rows,ref)):
            assert x[1:4]==y[1:4]
            if i%(2*B)>=B:assert x==y;continue
            _,names,values,_=inspect_prompt(x[0])
            q=wording(people[x[2]])
            assert q not in names
            assert bool(names)==(i%B>=8 and summary[people[x[2]]]['x']==1)
            assert all(v in {wording(t)for t,s in summary.items()if s['k']} for v in names)
        print(ds,seed,a,sum(v['exposed']for v in summary.values()),fp(rows))
    assert all(sorted(x)==[0,1,2,3]for x in treatments.values())
    assert set(treatments)==set(labels(ds,seed).values())
if __name__=='__main__':
    for ds in DSETS:
        for s in SEEDS:check(ds,s)
    print('passed 24 assignments')
