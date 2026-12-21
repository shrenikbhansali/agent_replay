"""Disjoint arrivals and randomized, exact-quota decisions from public schedules and the first retrieved record only."""
import sqlite3,sys,os,collections,itertools
import exhibit751 as house
import dialog763 as service
import priority839 as tools
from priority839 import ROOT,Path,load,hx,put,sha,np
OUT=ROOT/'results/program/874'
PLAN=ROOT/'notes/874_pre.md'
ORDERS={'ste':'1','home':'123','service':'12345'}
N={'ste':800,'home':504,'service':520}
SIZE={'ste':4,'home':6,'service':8}
P=('proportional','early','late')
Q=('uniform','recent','older')
BUDGET=(25,50,75)
PRE=(50,25,75)
T=256
POLICIES=[(0,'none','none'),(100,'all','all'),*itertools.product(BUDGET,P,Q)]
def sign(d,s):
    assert s in ORDERS[d]
    files=[Path(__file__),PLAN]
    if d=='ste':files+=[Path(tools.__file__),tools.OUT/'sealed.json']
    for m in ('olmo7','olmo1'):
        if d=='home':files+=[Path(house.__file__),house.OUT/m/(s+'.json')]
        if d=='service':files+=[Path(service.__file__),service.path(m,s)]
    return {str(f.resolve().relative_to(ROOT)):sha(f)for f in files}
def eligibility(d,s):
    data={};groups={}
    if d=='ste':
        frozen,_=tools.read()
        for j,h in frozen.items():
            data[int(j)]={k:q['recent'][0]for k,q in h.items()}
    if d=='service':
        for i in range(1,8):
            mem={x['key']:x['at']for x in service.state(s,i)[3]}
            msgs,links,near=service.questions(s,i)
            for m in ('olmo7','olmo1'):
                info=load(service.path(m,s))['questions'][i-1]
                assert hx(near)==info['pairs']and hx(msgs)==info['messages']and hx(links)==info['routes']
            data[i+1]={x['key']:int(mem[near[x['key']][0]]==i)for x in service.roster(s,i)}
            for x in service.roster(s,i):assert groups.setdefault(x['key'],x['dialogue'])==x['dialogue']
    if d=='home':
        for i in range(1,6):
            msgs,routes,bank,mem,near,index=house.material(s,i)
            at={x['key']:x['at']for x in mem}
            for m in ('olmo7','olmo1'):assert load(house.OUT/m/(s+'.json'))['ledger'][i-1]==index
            data[i+1]={x['case']:int(at[near[x['case']][0]]==i)for x in house.entries(s,i)}
    cap=SIZE[d]
    assert set(data)==set(range(2,cap+1))and len(data[cap])==N[d]
    assert all(set(q.values())=={0,1}for q in data.values())
    assert all(set(data[i])<set(data[i+1])for i in range(2,cap))
    keys=sorted(data[cap])
    if d!='service':groups={k:k for k in keys}
    assert len(set(groups.values()))==(256 if d=='service'else N[d])
    return dict(keys=keys,cluster=[groups[k]for k in keys],
                first=[min(i for i,q in data.items()if k in q)for k in keys],
                recent=[[data[i].get(k,-1)for k in keys]for i in range(2,cap+1)])
def scores(n,pre):
    assert 0<=pre<=n
    out={}
    for q in BUDGET:
        cap=n*q//100
        half=(2*cap*pre+n)//(2*n)if n else 0
        for name,x in zip(P,(half,min(cap,pre),max(0,cap+pre-n)),strict=True):
            assert 0<=x<=pre and 0<=cap-x<=n-pre
            out[q,name]=(x,cap-x)
    return out
def ranks(recent,jitter):
    assert len(np.unique(jitter))==len(recent)
    # Tie breaks are the same random permutation under every priority.
    return [np.argsort(z).argsort()for z in (jitter,jitter-recent,jitter+recent)]
def dispatch(n,pre,rec,coin):
    # No later-phase feature is accessible in the first phase.
    assert len(pre)==len(coin)==len(rec)==n and set(rec)<={0,1}
    allowance=scores(n,int(pre.sum()))
    uses=np.zeros((len(POLICIES),n),dtype=np.uint8);uses[1]=3
    for phase in (0,1):
        j=np.where(pre==(1-phase))[0];m=len(j)
        if not m:continue
        a=ranks(rec[j],coin[j]);row=2
        for budget,order in itertools.product(BUDGET,P):
            count=allowance[budget,order][phase]
            for t,rank in enumerate(a):
                selected=(rank<count).astype(np.uint8)
                assert selected.sum()==count
                # bit 0 = displayed, bit 1 = search incurred
                search=1 if t and 0<count<m else selected
                uses[row,j]=selected+2*search
                row+=1
        assert row==len(POLICIES)
    assert np.all((uses&1).sum(1)==np.array([n*q//100 for q,_,__ in POLICIES]))
    assert (uses!=1).all()
    return uses
def simulate(d,s,info):
    last=SIZE[d];n=len(info['keys'])
    groups=np.array(info['cluster']);unique,idx=np.unique(groups,return_inverse=True)
    first=np.array(info['first'])
    at=np.array([first[idx==j][0]for j in range(len(unique))])
    assert (at[idx]==first).all()
    rng=np.random.default_rng(int(hx(['traffic874',d,s])[:15],16))
    assignments=rng.integers(at,last+1,size=(T,len(unique)))[:,idx]
    uniform=rng.random((T,len(unique)))[:,idx]
    shared=rng.random(size=(T,n))
    recency=np.array(info['recent'],dtype=np.int8)[assignments-2,np.arange(n)]
    assert (assignments>=first).all()and np.all(recency>=0)
    actions=np.full((len(PRE),T,len(POLICIES),n),255,dtype=np.uint8)
    phases=np.stack([uniform<q/100 for q in PRE])
    for r in range(T):
        for release in range(2,last+1):
            keys=np.where(assignments[r]==release)[0]
            if not len(keys):continue
            for a in range(len(PRE)):
                early=phases[a,r,keys];recent=recency[r,keys]
                z=dispatch(len(keys),early,recent,shared[r,keys])
                actions[a,r][:,keys]=z
                if r==0:
                    back=dispatch(len(keys),early,np.where(early,recent,1-recent),shared[r,keys])
                    assert np.array_equal(z[:,early],back[:,early])
    assert set(np.unique(actions))<={0,2,3}
    assert np.all(phases[1]<=phases[0])and np.all(phases[0]<=phases[2])
    assert np.all((actions&1).sum(-1)==(actions[0,:,:, :]&1).sum(-1))
    return dict(release=assignments.astype(np.int8),early=phases,recent=recency,plans=actions)
def selftest():
    for n in (1,2,3,6,7,16,63):
        for b in range(n+1):
            u=np.arange(n);before=u<b;recent=(u%2).astype(int)
            z=dispatch(n,before,recent,(u+.5)/n)
            for j,(cap,p,q)in enumerate(POLICIES[2:],2):
                selected=z[j]&1;quota=n*cap//100
                assert int(selected.sum())==quota
                count=min(quota,b)if p=='early'else max(0,quota-(n-b))if p=='late'else int(quota*b/n+.5)
                assert selected[before].sum()==count
                for subset in (before,~before):
                    ranking=[int(x)for x in u[subset]]
                    ranking.sort(key=lambda k:0 if q=='uniform'else(-recent[k]if q=='recent'else recent[k]))
                    goal=selected[subset].sum()
                    assert list(u[(selected==1)&subset])==sorted(ranking[:int(goal)])
                assert np.sum(selected*np.ones(n))==quota
                # Planted reward for pre-update reads only.
                assert int((selected*before).sum())==count
            # Reverse recency injury, constant null and both no-aid and all-aid controls.
            assert np.all(z[0]==0)and np.all(z[1]==3)
            for i in range(2,len(z),3):
                vals=(z[i:i+3]&1)@(1-recent)
                assert vals[1]<=vals[0]<=vals[2]
    assert abs(np.mean([1,0,0])-1/3)<1e-12
def path(d,s):return OUT/d/s
def fetch(d,s):
    p=path(d,s);cert=load(p/'sealed.json')
    assert cert['sig']==sign(d,s)and cert['data']==sha(p/'decisions.npz')
    info=load(p/'schedule.json');assert cert['metadata']==sha(p/'schedule.json')
    assert cert['policies']==[list(x)for x in POLICIES]and cert['probabilities']==list(PRE)
    with np.load(p/'decisions.npz',allow_pickle=False)as f:out={k:f[k]for k in f}
    return info,out,sha(p/'sealed.json')
def run(d,s):
    sig=sign(d,s);info=eligibility(d,s)
    val=simulate(d,s,info)
    assert sign(d,s)==sig
    p=path(d,s);p.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(p/'decisions.npz',**val)
    f=put(p/'sealed.json',dict(job=os.environ['SLURM_JOB_ID'],sig=sig,policies=POLICIES,probabilities=PRE,
                 metadata=put(p/'schedule.json',info),data=sha(p/'decisions.npz')))
    x,y,stamp=fetch(d,s);assert info==x and f==stamp and all(np.array_equal(y[k],v)for k,v in val.items())
    print('verified',d,s,stamp,flush=True)
if __name__=='__main__':
    os.umask(0o077);selftest()
    for d in sys.argv[1:]:
        for s in ORDERS[d]:run(d,s)
