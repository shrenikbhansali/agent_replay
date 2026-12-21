"""Move each service's active exceptions around the calendar without changing training data."""
from cl_delta import *
from cl_service import assign,index
from cl_address import inspect_prompt
from itertools import product
from collections import defaultdict

G=4
P=N//4
ORDERS=tuple(tuple((x+a)%G for x in (0,1,3,2))for a in range(4))
BACKS=('other','silent')
SCHEDULES=tuple(range(5))
def seq(ds,seed):
    groups=[k for pair in assign(ds,seed)[0]for k in pair]
    roll(ds,seed,'chronology').shuffle(groups)
    return groups
def active(sched,phase,step):
    return ORDERS[sched][phase] if sched<4 else (phase+step)%4
def render(x,role,w,tag):
    return prompt(x,role,w),act(x,role,w),x[0],role,tag
def candidate(x,z,rng):
    # Exactly identical displayed values in the two nonblank versions.
    key=x[3];assert z!=default(x)
    n=len(x[2]['mapping']);ids=[j for j in range(n)if j!=key]
    alternative=rng.choice([j for j in ids if x[2]['mapping'][j]!=z])
    distractors=rng.sample([j for j in ids if j!=alternative],3)
    slot=rng.randrange(4)
    base=[(j,(x[2]['mapping'][j]+rng.choice([1,2]))%3)for j in distractors]
    hit=base.copy();hit.insert(slot,(key,z))
    ignore=base.copy();ignore.insert(slot,(alternative,z))
    return [render(x,'live',hit,'change'),render(x,'live',ignore,'other'),render(x,'live',[],'default')]
def base(ds,s):
    groups=seq(ds,s)
    rng=roll(ds,s,'calendar')
    pool={g:[]for g in groups}
    for x in data(ds,s,'new','train'):
        if x[2]['group']in pool:pool[x[2]['group']].append(x)
    cand={};fill={}
    labels=list(product(range(3),range(1,3)))*(P//6)
    assert len(labels)==P
    rng.shuffle(labels)
    for j,g in enumerate(groups):
        q={k:[x for x in pool[g]if default(x)==k]for k in range(3)}
        for v in q.values():rng.shuffle(v)
        cand[j]=[candidate(q[y].pop(),(y+a)%3,rng)for y,a in labels]
        other=pool[g]
        allx=[]
        while len(allx)<N*3:
            rng.shuffle(other);allx+=other
        fill[j]=allx[:N*3]
    old=training(ds,s,'warm')
    roll(ds,s,'replay').shuffle(old)
    timeline=[]
    for i in range(N):
        common=[];phase,t=divmod(i,P)
        for j in range(G):
            d0,d1,a=fill[j][3*i:3*i+3]
            y,a0=labels[t]
            assert cand[j][t][1][1]==y and cand[j][t][0][1]==(y+a0)%3
            common.append((j,cand[j][t]))
            for x in (d0,d1):common.append((-1,render(x,'live',[],'default')))
            gr=worlds(a,rng)
            common.append((-2,(render(a,'review',gr['other'],'other'),render(a,'review',[],'default'))))
        rng.shuffle(common)
        timeline.append((common,old[i*B:(i+1)*B]))
    return groups,timeline

def make(ds,s,back,sched,prepared=None):
    groups,timeline=prepared or base(ds,s)
    assert back in BACKS and sched in SCHEDULES
    rows=[];ages=[]
    for i,(entries,old)in enumerate(timeline):
        phase,t=divmod(i,P)
        j=active(sched,phase,t)
        ages.append(groups[j])
        for k,item in entries:
            if k==-1:r=item
            elif k==-2:r=item[int(back=='silent')]
            else:r=item[0 if k==j else 1+int(back=='silent')]
            rows.append(r)
        rows+=old
    assert len(rows)==2*B*N
    return rows,dict(groups=groups,schedule=sched,background=back,exposed=ages,multiset=fp(sorted(rows)))

def test(ds,s):
    design=base(ds,s)
    groups,tl=design
    user=index(ds,s,'train')
    for back in BACKS:
        initial=None
        for sched in SCHEDULES:
            rows,d=make(ds,s,back,sched,design)
            if initial is None:
                initial=rows;h=d['multiset']
            assert h==d['multiset']and Counter(rows)==Counter(initial)
            assert set(d['exposed'])==set(groups)and set(Counter(d['exposed']).values())=={P}
            for i in range(N):
                a,b,c=2*B*i,2*B*i+B,2*B*(i+1)
                assert Counter(x[1]for x in rows[a:b])==Counter(x[1]for x in initial[a:b])
                assert rows[b:c]==initial[b:c]
                assert [x[2:4]for x in rows[a:b]]==[x[2:4]for x in initial[a:b]]
                assert sum(x[4]=='change'for x in rows[a:b])==1
                for j in range(a,b):
                    row=rows[j]
                    pre,n,v,suf=inspect_prompt(row[0])
                    g,truth=user[row[2]]
                    if row[4]=='change':
                        assert g==d['exposed'][i]and v[n.index(truth)]==row[1]
                    else:assert truth not in n
                    if back=='other':
                        p0,n0,v0,s0=inspect_prompt(initial[j][0])
                        assert pre==p0 and v==v0 and suf==s0
                        assert sum(u!=w for u,w in zip(n,n0))==int(row!=initial[j])
            print(ds,s,back,sched,groups,h,fp(rows))
if __name__=='__main__':
    assert sorted((u,v)for t in ORDERS for u,v in zip(t,t[1:]))==[(a,b)for a in range(4)for b in range(4)if a!=b]
    for ds,s in product(DSETS,SEEDS):test(ds,s)
    print('matched calendars 60')
