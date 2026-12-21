"""Regroup CLINC B intents, preserving all defaults and paired role and action conditions."""
from cl_delta import *
from cl_service import assign,mate,side,histories,product,defaultdict
from cl_address import inspect_prompt,substitute
import copy

def regroup(ds,s):
    assert ds=='clinc'
    m=copy.deepcopy(policy(ds,s))
    pairs,single=assign(ds,s)
    active=sum(pairs,[])
    for y in range(3):
        positions=[(g,i)for g in active for i,v in enumerate(m[g]['mapping'])if v==y]
        orig=[m[g]['labels'][i]for g,i in positions]
        assert len(orig)==20
        roll(ds,s,'regroup',y).shuffle(orig)
        for (g,i),v in zip(positions,orig):m[g]['labels'][i]=v
    return m
def cases(ds,s,split):
    m=regroup(ds,s)
    lookup={k:(g,j)for g in m for j,k in enumerate(g['labels'])}
    out={}
    for x in data(ds,s,'new',split):
        name=x[2]['labels'][x[3]]
        group,j=lookup[name]
        a=(*x[:2],group,j)
        assert default(a)==default(x) and a[2]['cohort']=='new'
        out[x[0]]=a
    return out
def index(ds,s,split):
    return {u:(x[2]['group'],wording(x[2]['labels'][x[3]]))for u,x in cases(ds,s,split).items()}
def relabel(c,g):
    pre,keys,val,suf=c
    t=pre.split('\n')
    assert t[-3].startswith('Service: ')
    t[-3]=t[-3].rsplit(' ',1)[0]+' '+str(g)
    return '\n'.join(t),keys,val,suf
def base(ds,s):
    pairs,extra=assign(ds,s)
    people=cases(ds,s,'train')
    idx=index(ds,s,'train')
    blank=stream(ds,s,'empty',B);ref=blank.copy()
    pool=defaultdict(list);pos=[];rng=roll(ds,s,'scramble_train')
    for i,row in enumerate(blank):
        if i%(2*B)>=B:continue
        text,y,uid,role,view=row
        x=people[uid];g=x[2]['group']
        b,c=worlds(x,rng),'other'if i%B>=8 else'default'
        blank[i]=(prompt(x,role,[]),y,uid,role,view)
        ref[i]=(prompt(x,role,b[c]),y,uid,role,c)
        if c=='other':pool[g,role,y].append(i)
    for pair in pairs:
        for r,y in product(['live','review'],range(3)):
            a=[]
            for g in pair:
                b=pool[g,r,y]
                roll(ds,s,'match',g,y,r).shuffle(b);a.append(b)
            assert min(map(len,a))>0
            pos+=list(zip(*a))
    assert len(set(i for v in pos for i in v))==2*len(pos)>2000
    return idx,ref,blank,pos
def variants(ds,s):
    rng=roll(ds,s,'novel_lists');source=probes(ds,s,'new')
    people=cases(ds,s,'test')
    mp=mate(ds,s)
    ans={k:[]for k in ('header','header_opp','local','local_opp')}
    for start in range(0,len(source),5):
        rows=source[start:start+5]
        uid=rows[0][2];x=people[uid];g=x[2]['group']
        if g not in mp:
            for key in ans:ans[key]+=rows
            continue
        mark=inspect_prompt(rows[1][0])
        name=wording(x[2]['labels'][x[3]])
        slot=mark[1].index(name)
        other=inspect_prompt(rows[3][0])
        universe={wording(k):d for k,d in zip(x[2]['labels'],x[2]['mapping'])}
        replacements=[]
        for y in other[2]:
            valid=[k for k,v in universe.items()if k!=name and v!=y and k not in replacements]
            replacements.append(rng.choice(valid))
        for j,(text,y,k,role,view)in enumerate(rows):
            pre,ky,v,suf=c=inspect_prompt(text)
            assert k==uid
            if ky:
                assert len(ky)==len(v)==4
                q=replacements.copy()
                if j!=3:
                    assert ky[slot]==name
                    q[slot]=name
            else:q=[]
            for key in ans:
                new=g if not key.endswith('_opp')else mp[g]
                list_=(pre,q,v,suf)if key.startswith('local')else c
                ask=substitute(relabel(list_,new),v)
                ans[key].append((ask,y,k,role,view))
    return ans
def test(ds,s):
    q=base(ds,s);ref=stream(ds,s,'other',B)
    p=regroup(ds,s);m=policy(ds,s)
    active=side(ds,s)
    assert all(g['labels']==p[i]['labels']for i,g in enumerate(m)if i not in active)
    n=sum(a!=b for g,v in zip(m,p)for a,b in zip(g['labels'],v['labels']))
    assert n>40
    h=[]
    for i in range(4):
        rows,summary=histories(ds,s,i,q)
        assert all(x[1:4]==y[1:4]for x,y in zip(rows,ref))
        assert all(x==y for k,(x,y)in enumerate(zip(rows,ref))if k%(B*2)>=B)
        h.append(summary['boardhash'])
        print('train',s,i,summary['memos'],fp(rows))
    assert h[0]==h[2]!=h[1]==h[3]
    stored=probes(ds,s,'new');idx=index(ds,s,'test')
    for k,rows in variants(ds,s).items():
        assert len(stored)==len(rows)==5120
        for a,b in zip(stored,rows):
            assert a[1:]==b[1:]
            source,n,v,suf=inspect_prompt(a[0])
            dest,t,u,suf1=inspect_prompt(b[0])
            g,z=idx[a[2]]
            if g not in active:assert a==b
            elif k.startswith('header'):
                assert n==t and len(a[0])==len(b[0]) and sum(x!=y for x,y in zip(a[0],b[0]))<=1
            else:
                assert set(t)<={wording(x)for x in p[g]['labels']}
            assert (z in t)==(z in n)
            if z in t:assert n.index(z)==t.index(z)
            assert suf==suf1 and v==u
        print('test',s,k,fp(rows))
if __name__=='__main__':
    for s in SEEDS:test('clinc',s)
    print('checked 12')

