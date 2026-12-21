"""All outcomes of a four-entry service update, sharing one request, key order and checkpoint."""
from cl_recovery import *
from cl_calendar import ORDERS,seq
from cl_support_cube import eligible,normal
from functools import lru_cache

PER=64
CASES=4*PER
ACTIONS_ALL=np.array(list(product(range(3),repeat=4)),dtype=np.int64)
M=81
BLOCKS=('match','other','review')
CUBEARMS=tuple(k for k in FULL if k!='none')
def position(arr):
    v=np.asarray(arr)
    assert v.shape[-1]==4 and np.all((v>=0)&(v<3))
    return v@np.array([27,9,3,1])
def calendar(k,ds,s):
    g=seq(ds,s)
    if not k.startswith('sched')or k=='sched4':return {j:-1 for j in g}
    return {g[j]:t for t,j in enumerate(ORDERS[int(k[-1])])}
@lru_cache(None)
def population(ds,s):
    g=roll('counterfactual assignments',ds,s)
    table=[]
    for i,(group,requests)in enumerate(eligible(ds,s).items()):
        assert len(requests)>=PER
        for x in requests[:PER]:
            u,text,policy,key=x
            w=worlds(x,g)
            true=[j for j,(k,v) in enumerate(w['listed'])if k==key]
            assert len(true)==1
            y=default(x)
            rows={t:prompt(x,'review'if t=='review'else'live',w[t])for t in VIEWS}
            by={t:int(position([v for _,v in w[t]]))for t in VIEWS[1:]}
            prompt_set=[rows['listed'],rows['other'],rows['review']]
            frozen=[substitute(inspect_prompt(q),[0]*4)for q in prompt_set]
            original=[policy['mapping'][k]for k,_ in w['listed']]
            table.append(dict(uid=u,group=group,number=i,slot=true[0],usual=y,initial=original,key=wording(policy['labels'][key]),
                              blank=rows['default'],fixed=frozen,actual=by,source=rows))
    assert len(table)==CASES
    return table

def cases(ds,s,kind):
    tab=population(ds,s)
    if kind=='blank':
        return [(r['blank'],0,r['uid'],'query','blank')for r in tab]
    j=BLOCKS.index(kind)
    return [(substitute(x,a),0,r['uid'],'query',kind)for r in tab for x in [inspect_prompt(r['fixed'][j])]for a in ACTIONS_ALL]
def indexset(ds,s):
    return dict(pop=fp(population(ds,s)),**{k:fp(cases(ds,s,k))for k in ('blank',*BLOCKS)})
def check():
    assert np.array_equal(position(ACTIONS_ALL),np.arange(M))
    assert all(np.array_equal(ACTIONS_ALL[position(a)],a)for a in DESIGN.values())
    for ds,s in product(DSETS,SEEDS):
        tab=population(ds,s)
        info=inputs(ds,s,'new')
        d={x[0]:x for x in data(ds,s,'new','test')}
        used={normal(d[u][1])for u in info['ids'][:H+Q]}
        used|={normal(x[1])for c in COHORTS for x in data(ds,s,c,'train')}
        assert len({normal(d[r['uid']][1])for r in tab}-used)==CASES
        assert Counter(x['group']for x in tab)==Counter({i:PER for i in seq(ds,s)})
        assert all(len(set(calendar(k,ds,s).values()))==4 for k in CUBEARMS if k.startswith('sched')and k!='sched4')
        sets={k:cases(ds,s,k)for k in BLOCKS}
        for j,r in enumerate(tab):
            x=d[r['uid']];h=r['slot'];y=r['usual']
            assert r['blank']==prompt(x,'live',[])and y==default(x)==r['initial'][h]
            assert h in range(4)
            for a,k in enumerate(BLOCKS):
                order=[v for v in sets[k][j*M:(j+1)*M]]
                assert len(set(v[0]for v in order))==M
                for name in (('listed','change'),('other',),('review',))[a]:
                    assert order[r['actual'][name]][0]==r['source'][name]
                keynames=inspect_prompt(r['fixed'][a])[1]
                ids=[list(map(wording,x[2]['labels'])).index(v)for v in keynames]
                assert (x[3]not in ids)if a==1 else ids[h]==x[3]
                if not a:assert [x[2]['mapping'][u]for u in ids]==r['initial']
                for (text,label,uid,_,_),values in zip(order,ACTIONS_ALL,strict=True):
                    assert label==0 and uid==x[0]
                    mode='review'if a==2 else'live'
                    board=list(zip(ids,values))
                    assert prompt(x,mode,board)==text
                    assert act(x,mode,board)==(int(values[h])if a==0 else y)
            assert ACTIONS_ALL[r['actual']['listed'],h]==y!=ACTIONS_ALL[r['actual']['change'],h]
        print(ds,s,CASES,(1+len(BLOCKS)*M)*CASES,fp(tab),dict(Counter(r['slot']for r in tab)),flush=True)
if __name__=='__main__':check()
