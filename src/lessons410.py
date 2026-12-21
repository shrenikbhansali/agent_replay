"""410. Pure public program induction from a sequence of agents' successful submissions."""
from quality398 import ROOT,OUT,sha,read,write,examples,fit_linear,feat,VALUES
from lessons398 import transform_true
from edits396 import index,options,BASE,partition
from schoolscore import execute
from treeops import derive,parse,transform,Bad,fields,encode
from types import SimpleNamespace as NS
from collections import Counter,defaultdict
import numpy as np,math,itertools,sys,time,json
SRC=['actual','synthetic','prefix']
def approval(u,panel,j):
    """Record only an approved action. The public result partition certifies the wrong drafts."""
    bags=panel['eq'][1]
    assert j>=0 and bags[j]>=0
    def pair(i):
        assert panel['meta'][i][0]=='ok'
        return [panel['docs'][i]['sql'],panel['meta'][i]]
    seen=set();real=[]
    for i in range(3):
        if bags[i]<0 or bags[i]==bags[j]:continue
        p=pair(i)
        if p[0]not in seen:real.append(p);seen.add(p[0])
    return dict(approved=pair(j),actual=real,original=[p['sql']for p in panel['docs']])
def induction(w,book):
    c=Counter(approved=len(book));work={};codes={};proposed=[]
    for u,z in book.items():
        before=z['actual'];positive=z['approved'][0]
        target=parse(positive)
        for i,(q,_)in enumerate(before):
            c['pairs']+=1
            x=parse(q)
            try:r=derive(x,target)
            except Bad:continue
            out=transform(x,r)
            if not out:continue
            t=encode(r);codes[t]=json.loads(t)
            proposed.append((u,i,t,out))
            work.setdefault(u,{'approved':positive})
            work[u]['bad'+str(i)]=q;work[u]['out'+str(i)]=out
    c['proposed']=len(proposed)
    bank=defaultdict(list)
    if proposed:
        query={k:{u:v.get(k)for u,v in work.items()}for k in ['approved']+[p+str(i)for p in ('bad','out')for i in range(3)]}
        sig,cost=execute(dict(w,dev=list(work)),query)
        c['induction_calls']=cost
        c['induction_extra']=sum(len(set(val.values())-set(book[u]['original']))for u,val in work.items())
        for u,i,t,out in proposed:
            g=sig[u];a=g['approved'][1];b=g['bad'+str(i)][1];p=g['out'+str(i)][1]
            assert a and b and a[1]!=b[1]
            if p and p[0]==a[0]:
                c['exact']+=1
                bank[t].append(dict(u=u,db=w['work'][u]['db'],i=i,generated=out))
    data=[dict(op=codes[k],uses=bank[k],kind=fields(codes[k]))for k in sorted(bank,key=lambda t:(-len(bank[t]),t))]
    c['rules']=len(data)
    c['repeated']=sum(len({x['db']for x in r['uses']})>=2 for r in data)
    return data,c
def teach(w,book):
    bank,c=induction(w,book)
    a=NS(w=w,bank=bank);ref=index(a)
    docs={}
    for u,r in book.items():
        q=r['approved'][0];docs[u]=[q]+transform_true(a,u,q,ref)
    query={j:{u:Q[j]if j<len(Q)else None for u,Q in docs.items()}for j in range(7)}
    sig,cost=execute(dict(w,dev=list(book)),query)
    exampleset={};c['example_calls']=cost;c['example_extra']=0
    for u,Q in docs.items():
        c['example_extra']+=len(set(Q)-set(book[u]['original']))
        x=sig[u];p=x[0][1]
        assert p and list(x[0][0])==book[u]['approved'][1]
        neg=[[q,list(x[i][0])]for i,q in enumerate(Q)if x[i][1]and x[i][1][1]!=p[1]]
        c['synthetic']+=len(neg);c['synthetic_q']+=bool(neg)
        exampleset[u]=dict(approved=book[u]['approved'],actual=book[u]['actual'],synthetic=neg)
    # No positive examples of a new operator means no proposed edits, keep the incumbent.
    data={key:examples(w,exampleset,key)for key in SRC[:2]if any(r[key]for r in exampleset.values())}
    if data:data['prefix']=tuple(np.concatenate(g)for g in zip(*data.values()))
    learned={k:fit_linear(*args)for k,args in data.items()}
    return dict(bank=bank,learning=learned,counts=dict(c))
def rank(w,ids,panel,library):
    # Keep the order D,G,M of the actual three-call harness. The BASE indices are positional only.
    a=NS(w=w,bank=library['bank'],orig={'obs':panel},vh=[0,1,2],
         body={j:{u:panel[u]['docs'][i]for u in ids}for i,j in enumerate(BASE)})
    ref=index(a)
    ans={}
    for u in ids:
        q=options(a,u,ref)
        ans[u]=[dict(sql=r['sql'],dbs=r['dbs'],parent=r['parent'],kind=a.bank[r['rule']]['kind'],rule=r['rule'])for r in q[:4]]
    return ans
def observe(w,ids,panel,orders):
    Q={k:{u:panel[u]['docs'][k]['sql']for u in ids}for k in range(3)}
    for name,plans in orders.items():
        for k in range(4):
            Q[name+str(k)]={u:plans[u][k]['sql']if k<len(plans[u])else None for u in ids}
    rec,cost=execute(dict(w,dev=ids),Q)
    fp={};obs={}
    for u in ids:
        m,g=zip(*(rec[u][k]for k in Q))
        meta=[list(z)for z in m]
        assert meta[:3]==panel[u]['meta']and partition(g[:3])==panel[u]['eq']
        obs[u]=dict(eq=partition(g),meta=meta,docs=panel[u]['docs']+[dict(sql=Q[k][u])for k in list(Q)[3:]])
        fp[u]=list(g)
    return obs,fp,cost
def decide(w,ids,old,orders,obs,scores,arms):
    """Each comparison is learned only from inputs and public judgments on past blocks."""
    actions={tag:[]for tag in arms}
    for u in ids:
        b=old[u]['inc'];o=obs[u];eq=o['eq'][1]
        assert (b>=0)==(max(eq[:3])>=0)
        if b>=0:assert eq[b]>=0
        vals={}
        for j,z in enumerate(o['docs']):
            if eq[j]>=0:vals[j]=feat(w['work'][u]['q'],[z['sql'],o['meta'][j]])
        for tag,(edit,score,limit)in arms.items():
            n=min(len(orders[edit][u]),limit)
            first=3+list(orders).index(edit)*4
            ids2=list(range(first,first+n));J=[j for j in ids2 if eq[j]>=0 and eq[j]not in eq[:3]]
            pick=b;key=-1
            weights=scores.get(score)
            if J and weights is not None:
                assert b>=0
                def quality(j):return float(weights@vals[j])
                best=max(J,key=quality)
                if quality(best)>max(quality(j)for j in range(3)if j in vals)+VALUES['gate']+1.e-8:
                    pick=best;key=pick-first
            actions[tag].append(dict(inc=b,send=pick,edits=ids2,rank=key))
    return actions
def perform(w,ids,panel,policy,cur,first=None):
    orders={'now':rank(w,ids,panel,cur)}
    scores={k:np.array(t['w'])for k,t in cur['learning'].items()}
    arms={'current':('now','prefix',4),'top':('now','prefix',1),'actual':('now','actual',4),'synthetic':('now','synthetic',4)}
    if first is not None:
        orders['first']=rank(w,ids,panel,first)
        if 'prefix'in first['learning']:scores['begin']=np.array(first['learning']['prefix']['w'])
        arms.update(frozen=('first','begin',4),newscore=('first','prefix',4),newedits=('now','begin',4))
    o,f,cost=observe(w,ids,panel,orders)
    actions=decide(w,ids,policy,orders,o,scores,arms)
    return dict(order=orders,cost=cost,actions=actions),o,f

