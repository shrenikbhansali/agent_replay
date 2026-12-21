"""379. Build a blocked experiment with a common set of teacher targets.
Uses frozen likelihood scores on past approvals only. No generation or later feedback here."""
from approvalprob import OUT,ROOT,DATA,args,name,files,tokenizeall,SEED,read,write,sha,complete
from contextbank import create,public,multiple,hashed
import sys,itertools,collections,numpy as np
COND=('help','hinder','coin','shuffled')
def prior(s):
    [p]=(ROOT/'runs').glob(name(s)+'_*/complete.json')
    return p
def inputs(s):return files(s)+[ROOT/'src'/'pairbank.py',ROOT/'notes'/'379_pairing_pre.md',prior(s),DATA]
def path(s):return OUT/('plan_'+s+'.json')
def stamp(s):return {p.name:sha(p)for p in inputs(s)}
def planned(s):
    plan=read(path(s))
    assert plan['files']==stamp(s)
    return plan
def verify(s,tok):
    from exercisecheck import verify_model
    p=prior(s);d=p.parent;z=read(p)
    assert not z['cudnn']and read(d/'args.json')==vars(args(s))and d.name.endswith('_'+z['job'])
    h=read(d/'hashes.json')
    assert h=={q.name:sha(q)for q in files(s)}
    assert all(sha(d/'code'/k)==v for k,v in h.items())
    verify_model(tok,s,d,SEED)
    base,fit=complete(s,'adapt','fit')
    assert z['model']==sha(base/'complete.json')and z['adapter']==fit['adapter']and z['corpus']==sha(DATA)
    assert create()==read(DATA)
    view=tokenizeall(tok)
    ids=[u for u,q,t in view['D']]
    val={};report={}
    for k in 'UD':
        for v in 'DMX':
            key=k+v
            g=d/(key+'.json')
            assert z['evaluation'][key]==sha(g)
            body=read(g);items=body['data']
            assert set(items)==set(ids)and body['check']<.025
            arr=[]
            for u,q,t in view[v]:
                a=items[u]
                assert len(a['hit'])==len(a['loss'])==a['n']==len(t)and a['prompt']==len(q)
                assert min(a['loss'])>=0 and np.isfinite(a['loss']).all()and set(a['hit'])<={0,1}
                arr.append([len(q),len(t),sum(a['loss']),sum(a['hit'])])
            val[key]=np.asarray(arr)
            n,l,h,c=val[key].sum(0)
            assert n==body['inputs']and l==body['outputs']
            report[key]=dict(inputs=int(n),outputs=int(l),nll=h/l,hit=c/l)
    return ids,val,report
def pairs(ids,db,features):
    groups=collections.defaultdict(list)
    for j,u in enumerate(ids):groups[db[u]['db']].append(j)
    def block(js):
        remaining=set(js)
        dist=sorted((float(np.square(features[g]-features[h]).sum()),g,h)for g,h in itertools.combinations(js,2))
        found=[]
        for d,i,j in dist:
            if i not in remaining or j not in remaining:continue
            found.append([i,j])
            remaining.remove(i);remaining.remove(j)
            if len(remaining)<2:break
        assert len(remaining)<=1
        return found,sorted(remaining)
    P=[];odd=[]
    for cand in groups.values():
        b,q=block(cand);P+=b;odd+=q
    b,q=block(odd);P+=b
    assert len(q)==1 and sorted([k for p in P for k in p]+q)==list(range(len(ids)))
    return P,b,q
def build(s,tok):
    ids,a,report=verify(s,tok)
    db=public()['work']
    nd,l,loss,_=a['UD'].T
    delta=a['UM'][:,0]-nd
    assert delta.min()>0
    F=np.log(np.column_stack([l,nd,delta,.05+loss/l]))
    F=(F-F.mean(0))/F.std(0)
    P,across,q=pairs(ids,db,F)
    rel=lambda k:(a[k+'D'][:,2]-a[k+'M'][:,2])/l
    gap=rel('U');diff=(a['UX'][:,2]-a['UM'][:,2])/l
    high=[];low=[];coin=[]
    for i,j in P:
        if (gap[i],ids[i])<(gap[j],ids[j]):i,j=j,i
        high.append(i);low.append(j)
        # Sorted record ids make random assignment independent of which approval had larger b.
        labels=sorted((i,j))
        h=hashed('379|'+ids[labels[0]]+'|'+ids[labels[1]])
        coin.append(labels[int(h[-1],16)%2])
    assert len(P)==1135 and set(high).isdisjoint(low)
    grp={k:[ids[j]for j in sorted(v)]for k,v in [('help',high),('hinder',low),('coin',coin)]}
    grp['shuffled']=grp['coin']
    stats={}
    for k,t in [('help',high),('hinder',low),('coin',coin),('all',list(range(len(ids))))]:
        stats[k]=dict(n=len(t),adv=gap[t].mean(),relevance=diff[t].mean(),after=rel('D')[t].mean(),
            positive=(gap[t]>0).mean(),extra=delta[t].mean(),length=l[t].mean(),prefix=nd[t].mean(),
            nll=(loss/l)[t].mean(),total=int(nd.sum()+delta[t].sum()))
    return dict(files=stamp(s),ids=ids,routes=grp,pairs=P,extra=across,odd=q,
        adv=gap.tolist(),relevance=diff.tolist(),reported=report,stats=stats)
def trials(s,condition,plan=None):
    assert condition in COND
    if plan is None:plan=planned(s)
    ap=read(DATA)
    assert [u for u,p,t in ap['examples']]==plan['ids']
    choose=set(plan['routes'][condition])
    assert len(choose)==1135
    if condition=='shuffled':
        db=public()['work']
        ans={u:t for u,p,t in ap['examples']}
    book=[]
    for u,p,t in ap['examples']:
        if u in choose:
            if condition=='shuffled':
                js=ap['matches'][u];assert len(js)==3
                prompt=multiple([(db[x]['q'],ans[y])for x,y in zip(js,js[1:]+js[:1])],p)
            else:prompt=ap['prompts'][u]['M']
        else:prompt=p
        book.append([u,prompt,t])
    return book
def save(s):
    from panelverify import tokenizer
    from schoollm import tokenize
    tok=tokenizer(s);z=build(s,tok)
    print('blocked',s,len(z['pairs']),len(z['extra']),z['reported'])
    for k,v in z['stats'].items():print('stats',s,k,v)
    direct=tokenizeall(tok)['D']
    for k in COND:
        b=tokenize(tok,trials(s,k,z))
        assert [(u,t)for u,p,t in b]==[(u,t)for u,p,t in direct]
        print('prefix',k,len(b),sum(len(p)for u,p,t in b),max(len(p)+len(t)for u,p,t in b))
    OUT.mkdir(exist_ok=True)
    assert not path(s).exists()
    print('frozen',s,write(path(s),z))
if __name__=='__main__':save(sys.argv[1])
