"""384. Public menus, learning decisions and one submitted record per request.
No reference SQL or hidden labels are read by this module."""
import agent_signals
from drafts import ROOT,HOME,read,write,sha,public,hashed
from querybasis import qinfo,rules,raw
from retune import basic,fit,deploy,possibilities,NS
from classpanel import reduce_panel,serve
from school import batches
from refresh import normalize,multiple,text,keys
import sys,os,collections,numpy as np,math,random,itertools
OUT=HOME/'teaching381'/'loop384'
ARMS=('paired','flat','ordinary','greedy','all','weighted')
SEEDS=(3841,3842,3843,3844)
def args(s,arm,seed):
    assert s in ('1','7')and arm in ARMS and int(seed)in SEEDS
    return NS(size=s,arm=arm,seed=int(seed),W=128 if s=='7'else 48,M=24 if s=='7'else 12,alpha=1/3,
        blocks=3,width=1437,rank=8,limit=160,batch=16,peak=1.e-4,epochs=2)
def block(v,a,r):
    assert 1<=r<=a.blocks
    U=v['stream'][(r-1)*a.width:r*a.width];assert len(U)==a.width
    return U
def order(a,r,U):
    x=list(U)
    random.Random(f'384|perm|{a.seed}|{r}').shuffle(x)
    return x
def uniform(seed,key,u):
    return (int(hashed(f'384|{key}|{seed}|{u}')[:13],16)+.5)*2.**-52
def init(v):return NS(v=v,work=v['work'],prompts=read(HOME/'prompts.json'))
def base(env,u,col):
    g=env.work[u]['actions'][col]
    return env.prompts[g]
def start(s,v,U):
    v0,x,o=raw(s,4);assert v0==v
    data={}
    for u in U:
        cols=[1,0,3]
        body=[x[v['work'][u]['actions'][j]]for j in cols]
        data[u]=[dict(sql=z['sql'],how=z.get('how'),eos=z['eos'],inp=z['inp'],out=z['out'])for z in body]
    return data
def memory(env,archive,U):
    # Rank absolute lexical matches over past approvals. Never use the target database or an identical normalized question.
    ids=[t[0]for t in archive];answers={u:q for u,q in archive}
    db=env.work;assert len(ids)==len(answers)and not set(ids).intersection(U)
    freq=keys(*[[text(db[u]['q'])for u in q]for q in (ids,U)])if ids else np.empty((len(U),0))
    out={};lookup={}
    for i,u in enumerate(U):
        used={db[u]['db']};chosen=[]
        for j in np.argsort(-freq[i],kind='stable'):
            x=ids[j];d=db[x]['db']
            if d in used or normalize(db[x]['q'])==normalize(db[u]['q']):continue
            chosen.append(x);used.add(d)
            if len(chosen)==3:break
        if len(chosen)<3:chosen=[]
        lookup[u]=chosen
        ex=[(db[x]['q'],answers[x])for x in chosen]
        prompt=base(env,u,1)
        out[u]=[prompt,base(env,u,0),multiple(ex,prompt)if ex else base(env,u,3)]
    return out,lookup
def assemble(v,U,docs,execute,partition):
    sql={str(i):{u:docs[u][i]['sql']for u in U}for i in range(3)}
    runs,calls=execute(dict(v,dev=U),sql)
    obs={};fp={}
    for u in U:
        meta,sig=zip(*(runs[u][k]for k in sql))
        obs[u]=dict(meta=[list(z)for z in meta],eq=partition(sig),docs=docs[u])
        fp[u]=list(sig)
    return obs,fp,calls
def features(env,U,obs):
    f=[];vs=[];ii=[];jj=[];g=[]
    for i,u in enumerate(U):
        r=obs[u];e=r['eq'];g.append(e)
        q=qinfo(env.work[u]['q'])
        f.append(basic(q,3))
        for j,z in enumerate(r['docs']):
            st=r['meta'][j];assert (e[0][j]>=0)==(st[0]=='ok')
            if e[0][j]>=0:
                vs.append(rules(q,z['sql'],j,st,e,z,[False]*3))
                ii.append(i);jj.append(j)
    x=np.asarray(f);y=np.asarray(vs);g=np.asarray(g,int)
    z=np.zeros((*x.shape[:2],y.shape[1]));z[ii,jj]=y*.25
    val=g[:,0]>=0
    eq=(g[:,:,:,None]==g[:,:,None,:])&val[:,None,:,None]
    return NS(x=x,z=np.concatenate([x,z],axis=2),eq=eq,valid=val,n=len(U),g=g,tag=('D','G','M'),v='384')
def apply(env,U,obs,model):
    b=features(env,U,obs)
    vote=deploy(b,'vote',{'rule':'vote012'})
    act=deploy(b,'set',model)if model is not None else vote
    return {u:dict(inc=int(act[i])if b.valid[i].any()else -1,
                       vote=int(vote[i])if b.valid[i].any()else -1)for i,u in enumerate(U)}
def refit(env,history):
    # history is the public three-procedure panel plus a released incumbent judgment.
    U=[r['uid']for r in history]
    assert len(U)==len(set(U))and len(U)>5
    obs={u:r['obs']for u,r in zip(U,history)}
    b=features(env,U,obs)
    inc=[r['action']for r in history];y=[r['bit']for r in history]
    assert min(inc)>=0 and np.all(b.valid[np.arange(len(U)),inc])
    g=np.concatenate([b.g,b.g[np.arange(len(U)),:,inc][:,:,None]],axis=2)
    b.t=possibilities(g,y)
    return fit(b,'set')
def horizons(a,arm):
    if arm=='all':return a.width,a.width
    return a.W,a.M
def take(a,r,U,obs,choice,judge,redirect=True):
    """The judge callable is the sole private interface. An output serving no learning purpose is never exposed."""
    arm=a.arm
    W,M=horizons(a,arm)
    both=arm in ('paired','flat')
    greedy=arm in ('greedy','all')
    weighted=arm=='weighted'
    log=[];practice=[];demo=[];feedback=[]
    seq=order(a,r,U)
    α=a.alpha
    for k,u in enumerate(seq):
        b=obs[u];s=choice[u]['inc'];g=reduce_panel(b['eq'],s if s>=0 else None)
        assert g.inc==s
        if not g.m:
            assert s<0
            log.append(dict(uid=u,m=0,send=-1,virtual=-1,grade=None,review=False,skip=False,live=[]))
            continue
        p=serve(g,0. if greedy else α)
        q=uniform(a.seed,'virtual',u)
        j=min(g.m-1,int(np.searchsorted(p.cumsum(),q,side='right')))
        assert p[j]>0
        # Direct status uses the exact ordered answer. A discarded reordering is not counted as a win.
        eligible=[arm in ('all','flat')or g.slot[0]!=i for i in range(g.m)]
        active=[bool(len(practice)<W or (eligible[i]and len(demo)<M))for i in range(g.m)]
        skip=bool(both and redirect and j!=0 and not active[j])
        action=g.rep[0 if skip else j]
        y=int(judge(u,action))
        assert y in (0,1)
        h=j==0
        if h:
            assert action==s
            feedback.append(dict(uid=u,obs=b,action=s,bit=y))
        # Switches cannot alter either reservoir or the set of harness records.
        take_record=(not skip and y and (not both or uniform(a.seed,'approve',u)*p[j]<α))
        if take_record and (active[j]or weighted):
            score=-math.log(uniform(a.seed,'weight',u))*float(p[j])if weighted else float(k)
            payload=(score,k,u,b['docs'][action]['sql'])
            assert payload[-1]is not None
            if len(practice)<W or weighted:practice.append(payload)
            if eligible[j]and (len(demo)<M or weighted):demo.append(payload)
        log.append(dict(uid=u,m=g.m,send=action,virtual=g.rep[j],grade=y,review=h,skip=skip,live=active))
    def retain(records,c):
        # Ordering of teaching is controlled by public priority even for the weighted subset.
        return [[u,text]for _,_,u,text in sorted(sorted(records)[:c],key=lambda e:e[1])]
    return NS(W=retain(practice,W),M=retain(demo,M),H=feedback,log=log)
def trainrows(env,a,records,r):
    rows=[[u,base(env,u,1),q]for u,q in records]
    n=len(rows);assert n>0
    size=math.ceil(n*a.epochs/a.batch)
    steps=batches(a.seed*10+r,n,steps=size,batch=a.batch)
    assert sorted(sum(steps,[])[:n])==list(range(n))
    return rows,steps
