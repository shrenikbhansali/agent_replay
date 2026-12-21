"""Conditional evaluation of schedules drawn without answers, over disjoint request streams."""
import os,sys,sqlite3,csv,collections,time
import traffic874 as plan
from traffic874 import np,sha,hx,load,put,PRE,POLICIES,BUDGET,T,ORDERS,SIZE,N,ROOT,Path
OUT=ROOT/'results/program/875'
FITS=dict(ste=('BE','D','RE'),home=('VX','VM','VL'),service=('B','M','L'))
PHASE=('after','before')
FIELDS=('win','inputs','outputs')
R=10000
def inputdir(d,m,s):
    p=ROOT/'results/program'
    if d=='ste':return p/'809'/m
    if d=='home':return p/'755'/m/s
    if d=='service':return p/'765'/m/'12345_MLBP'
    raise KeyError(d)
def rows(d,m,s):
    src=inputdir(d,m,s)
    a=load(src/'checked.json');p=src/'cases.csv'
    assert sha(p)==a['files']['cases']
    with p.open()as f:
        for x in csv.DictReader(f):
            if x.get('order',s)!=s:continue
            r=int(x['release'])
            if d=='ste':
                assert x['model']==m
                v=x['fit']
                if v not in FITS[d]or x['view']not in ('D','RE'):continue
                yield v,r,x['when'],x['key'],x['api'],x['source'],int(x['E_near_new']),int(x['view']=='RE'),[int(x[k])for k in ('joint','inputs','outputs')]
            if d=='home':
                v=x['variant'];near=int(x['neighbor'])==r
                assert x['p_age']==('R'if near and x['state']=='before'else'D')
                for mode in 'DR':
                    yield v,r,x['state'],x['case'],x['room'],'all',near,int(mode=='R'),[int(x[mode+'_'+k])for k in FIELDS]
            if d=='service':
                assert x['m']==m
                v=x['policy']
                if v not in FITS[d]:continue
                assert x['view']in ('F','L')
                yield v,r,x['phase'],x['decision'],x['dialogue'],x['service'],None,int(x['view']=='L'),[int(x[k])for k in ('joint','inputs','outputs')]
def records(d,m,s,info):
    j={k:i for i,k in enumerate(info['keys'])}
    table=np.full((SIZE[d]-1,2,N[d],2,3,3),-1,dtype=np.int32)
    groups={};strata={}
    for v,r,p,k,g,a,recent,h,q in rows(d,m,s):
        i=j[k]
        if d=='service':assert g==info['cluster'][i]
        assert recent is None or recent==info['recent'][r-2][i]
        assert groups.setdefault(i,g)==g and strata.setdefault(g,a)==a
        cell=table[r-2,PHASE.index(p),i,h,FITS[d].index(v)]
        assert cell[0]==-1 and q[0]in (0,1)and q[1]>0 and q[2]>=0
        cell[:]=q
    available=np.asarray(info['recent'])>=0
    assert np.array_equal((table[:,:,:,0,0,0]>=0),np.repeat(available[:,None,:],2,axis=1))
    assert np.all(table.transpose(0,2,1,3,4,5)[available]>=0)
    assert len(strata)==dict(service=256,home=55,ste=50)[d]
    assert len(groups)==N[d]
    return table,([groups[i]for i in range(N[d])],strata)
def evaluation(draw,table,a):
    # A decision uses ONE response at its assigned release and phase.
    n=len(draw['release'][0]);queries=np.arange(n)
    selected=table[draw['release']-2,draw['early'][a].astype(int),queries]
    assert np.min(selected)>=0
    base=selected[:,:,0].astype(float)
    delta=selected[:,:,1]-base
    uses=draw['plans'][a]
    show=(uses&1).astype(float)
    assert np.all((uses>>1)>=show)
    # Each tensor contains success, prompt tokens and new tokens.
    total=base.mean(1)[:,None]+np.einsum('tpn,tnfm->tpfm',show,delta)/n
    request=base[...,0].mean(0)[None]+np.einsum('tpn,tnf->pnf',show,delta[...,0])/len(uses)
    assert np.allclose(total.mean(0)[...,0],request.mean(1))
    for k in [0,len(show)-1]:
        explicit=selected[k,queries,show[k].astype(int)]
        assert np.allclose(total[k],explicit.mean(1))
    assert np.allclose(request[0],base[...,0].mean(0))
    assert np.allclose(request[1],selected[:,:,1,:,0].mean(0))
    return dict(mixed=request.transpose(0,2,1),sim=total[...,0],cost=total.mean(0)[...,1:],
                usage=np.stack([show.mean((0,2)),(uses>>1).mean((0,2)),(show*draw['early'][a,:,None]).mean((0,2))],-1))
def bootstrap(meta):
    groups,strata=meta
    strata_set=sorted(set(strata.values()))
    names=sorted(strata)
    ix={k:i for i,k in enumerate(names)}
    rng=np.random.default_rng(44875)
    mass=np.zeros((R,len(names)))
    for s in strata_set:
        j=[ix[k]for k in names if strata[k]==s]
        mass[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=R)
    mark=np.array([ix[k]for k in groups]);units=np.bincount(mark)
    denominator=mass@units
    assert np.all(denominator>0)
    return mark,mass/denominator[:,None]
def combine(fragments):
    assert fragments
    return {k:np.mean([x[k]for x in fragments],axis=0)for k in fragments[0]}
def summaries(d,m,s,each,a,boot,means,comparisons):
    mark,w=boot
    k=len(POLICIES);n=len(mark)
    stacked=np.concatenate([np.bincount(mark,weights=q)[None]for q in each['mixed'].reshape(-1,n)],axis=0)
    interval=(w@stacked.T).reshape(R,k,3)
    est=each['mixed'].mean(2);rep=each['sim']
    assert np.allclose(est,rep.mean(0))
    assert np.all((interval>=-1e-9)&(interval<1+1e-9))
    for j,(q,p,b)in enumerate(POLICIES):
        for i,v in enumerate(FITS[d]):
            record=dict(data=d,model=m,order=s,pre=PRE[a],fit=v,quota=q,clock=p,priority=b)
            inp,out=each['cost'][j,i]
            display,lookup,first=each['usage'][j]
            def stats(h,draw,sampled):
                lo,hi=np.quantile(draw,[.025,.975]);p5,p95=np.quantile(sampled,[.05,.95])
                return dict(estimate=h,lo=lo,hi=hi,p05=p5,p95=p95)
            means.append(dict(**record,**stats(est[j,i],interval[:,j,i],rep[:,j,i]),
                         display=display,search=lookup,early=first,inputs=inp,outputs=out))
            if not(q in BUDGET and p=='early'and b in ('recent','uniform')):continue
            for z,(u,t,y)in enumerate(POLICIES):
                if u not in (q,0,100):continue
                for l,o in enumerate(FITS[d]):
                    if (z,l)==(j,i)or(i!=l and i):continue
                    if b=='uniform'and not(i==l and y=='uniform'):continue
                    val=est[j,i]-est[z,l]
                    paired=interval[:,j,i]-interval[:,z,l];sims=rep[:,j,i]-rep[:,z,l]
                    comparisons.append(dict(**record,base=o,cap=u,schedule=t,rank=y,
                         **stats(val,paired,sims),search=lookup-each['usage'][z,1],
                         inputs=inp-each['cost'][z,l,0],outputs=out-each['cost'][z,l,1]))
def write(dst,t):
    assert t
    with dst.open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(t[0]))
        w.writeheader();w.writerows(t)
    return sha(dst)
def assess(d,m):
    assert m in ('olmo7','olmo1')
    out=OUT/d/m;assert not out.exists()
    sig={};meta=None;boot=None
    means=[];comparisons=[];values=[[]for _ in PRE]
    for s in ORDERS[d]:
        info,schedule,seal=plan.fetch(d,s)
        source=inputdir(d,m,s)/'checked.json'
        previous=sha(source)
        table,population=records(d,m,s,info)
        if meta is None:meta=population;boot=bootstrap(meta)
        assert meta==population and previous==sha(source)
        sig[s]=dict(arrivals=seal,source=previous)
        for a in range(len(PRE)):
            fragment=evaluation(schedule,table,a)
            values[a].append(fragment)
            summaries(d,m,s,fragment,a,boot,means,comparisons)
        print('order',d,m,s,len(means),flush=True)
    for a in range(len(PRE)):
        summaries(d,m,'all',combine(values[a]),a,boot,means,comparisons)
    out.mkdir(exist_ok=False,parents=True)
    files={k:write(out/(k+'.csv'),t)for k,t in [('means',means),('paired',comparisons)]}
    f=put(out/'checked.json',dict(roster=hx(meta),files=files,sources=sig,script=sha(Path(__file__)),draws=R,
                                cases=N[d],job=os.environ['SLURM_JOB_ID']))
    print('verified',d,m,f,flush=True)
def test():
    n=40;t=16
    g=np.arange(n);early=(g%2==1);new=(g%4>1)
    batch=np.repeat(early[None],t,axis=0)
    policy=np.stack([plan.dispatch(n,early,new.astype(int),(g+.5)/n)for _ in range(t)])
    draw=dict(plans=policy[None],release=np.full((t,n),2,dtype=int),early=batch[None])
    q=np.zeros((1,2,n,2,3,3),dtype=int)
    q[0,1,:,1,0,0]=1
    q[0,:,:,1,1,0]=1-new
    q[0,:,:,:,2,0]=1
    q[0,:,:,1,:,1]=100;q[0,:,:,0,:,1]=50
    z=evaluation(draw,q,0);mean=z['mixed'].mean(2)
    assert np.all(mean[:,2]==1)and np.allclose(z['cost'][:,0,0],50+50*z['usage'][:,0])
    def score(clock,p,fit):
        return mean[POLICIES.index((25,clock,p)),fit]
    assert score('early','recent',0)==.25 and score('late','older',0)==0
    assert score('proportional','uniform',0)==.125
    assert score('early','recent',1)==0 and score('early','older',1)==.25
    assert np.all(z['sim']==mean)
    mark,w=bootstrap((['a','b','b','b','c'],{'a':1,'b':1,'c':2}))
    assert np.allclose(w@np.bincount(mark),1)
    assert np.allclose(w@np.array([1,0,0]),w[:,0])
    assert set(np.round(w[:,0],6))=={0.,.2,round(2/3,6)}
    print('null and planted checks passed',flush=True)
if __name__=='__main__':
    os.umask(0o077);test()
    for arg in sys.argv[1:]:
        d,m=arg.split('-')
        assess(d,'olmo'+m)
