"""364. Recompile an action selector with old judgments on wholly new proposals."""
from renew import D,ROOT,observed,trusted,read,write,sha,datafile,KEYS,VER,ALL,source
from drafts import public
from versiontests import possibilities,gap,rate,select,menu,rule
from querybasis import qinfo,rules
import numpy as np,sys,json,math,time
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from types import SimpleNamespace as NS
PANELS=('DGMX','DGM','DG')
METHODS=('before','before_pos','known','positive','set','set_pos','weak')
def result(s):return D/f'rules_{s}.json'
def files(s):return source(s)+[datafile(s)]+[ROOT/'src'/q for q in ('retune.py','versiontests.py','querybasis.py','graph_tasks.py')]
def basic(q,m):
    z=np.r_[q[0],q[1]]
    return np.concatenate([np.tile(.14*z,(m,1)),np.eye(m),
        (.18*np.eye(m)[:,:,None]*z[None,None,:]).reshape(m,-1)],axis=1)
def make(s,v,tag,r,w,body):
    n=len(r['probe']);uids=r['probe']+r['dev'];m=len(tag);l=len(uids)
    assert tag in PANELS and r['keys']==KEYS
    columns=[KEYS.index(v+c)for c in tag]
    raw=np.array([r['obs'][u]['eq']for u in uids],int)
    g=raw[:,:,columns+[-1]]
    h=possibilities(g[:n],r['y'])
    valid=g[:,0,:m]>=0
    eq=(g[:,:,:m,None]==g[:,:,None,:m])&valid[:,None,:,None]
    assert np.array_equal(h.eq,eq[:n]) and np.array_equal(h.valid,valid[:n])
    f=[];ii=[];jj=[];slots=[]
    for i,u in enumerate(uids):
        q=qinfo(w['work'][u]['q']);f.append(basic(q,m))
        loc=g[i,:,:m].tolist()
        for j,k in enumerate(tag):
            z=body[v]['records'][k][u]
            st=r['obs'][u]['meta'][columns[j]]
            assert valid[i,j]==(st[0]=='ok')
            if valid[i,j]:
                slots.append(rules(q,z['sql'],j,st,loc,z,[False]*m))
                ii.append(i);jj.append(j)
    x=np.stack(f,axis=0);a=np.stack(slots,axis=0)
    # Each row encodes the question, procedure, then public execution and alignment rules.
    q=np.zeros((l,m,a.shape[1]));q[ii,jj]=a*.25
    return NS(x=x,z=np.concatenate([x,q],2),t=h,valid=valid,eq=eq,n=n,g=g,tag=tag,v=v,idx=columns)
def obj(score,t,method):
    if method.startswith('set'):
        # Mixture of ordered and bag latent classes plus one unit of outside mass.
        # Duplicate outputs sum their weights. The admissible latent classes are
        # determined after projecting to the K new actions.
        a=t.valid.sum(1).clip(1)
        L=np.concatenate([np.zeros((len(a),1)),np.where(t.valid,score-np.log(a[:,None]),-np.inf)],axis=1)
        frac=np.column_stack([t.null,t.allow.mean(axis=1)])
        good=np.where(frac>0,L+np.log(frac.clip(1.e-30)), -np.inf)
        Z=logsumexp(L,axis=1,keepdims=True);H=logsumexp(good,axis=1,keepdims=True)
        weight=(t.y if method=='set_pos'else np.ones(len(a)))[:,None]
        e=(Z-H)*weight
        grad=(np.exp(L-Z)-np.exp(good-H))*weight
        return e.sum(),grad[:,1:]
    if method=='weak':
        adv=((t.diff>0)&(t.diff.transpose(0,2,1)<=0))&t.valid[:,:,None]&t.valid[:,None,:]
        margin=score[:,None,:]-score[:,:,None]
        loss=np.logaddexp(0.,margin)*adv
        g=expit(margin)*adv
        return loss.sum(),g.sum(1)-g.sum(2)
    assert method in ('before','before_pos','known','positive')
    weight=(t.lo==t.hi)
    if not method.startswith('before'):weight &= t.valid
    if method in ('before_pos','positive'):weight &= t.y[:,None].astype(bool)
    loss=np.logaddexp(0.,score)-score*t.lo
    return (loss*weight).sum(),(expit(score)-t.lo)*weight
def view(b,method):return b.x if method.startswith('before')else b.z
def fit(b,method):
    x=view(b,method)[:b.n];X=x.reshape(-1,x.shape[2])
    def loss(w):
        L,g=obj((X@w).reshape(x.shape[:2]),b.t,method)
        return L+.5*(w@w),X.T@g.ravel()+w
    r=minimize(loss,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':400,'ftol':1.e-12,'gtol':1.e-7,'maxls':48})
    norm=float(np.max(np.abs(r.jac)))
    assert np.isfinite(r.fun)and norm<.005,(b.v,b.tag,method,r.message,r.nit,r.fun,norm)
    return dict(w=r.x.tolist(),grad=norm,loss=float(r.fun),steps=int(r.nit))
def deploy(b,method,fit):
    if 'id'in fit:return np.full(len(b.g),fit['id'],int)
    if 'rule'in fit:
        ruleID=fit['rule']
        if ruleID.startswith('single'):return np.full(len(b.g),int(ruleID[6:]),int)
        mode='vote'if ruleID.startswith('vote')else'first'
        return rule(b.valid,b.eq,[int(x)for x in ruleID[len(mode):]],mode)
    s=view(b,method)@np.array(fit['w'])
    if method.startswith('before'):return s.argmax(1)
    if method.startswith('set'):
        # Rank by total mass agreeing with an action. Outside choices never support a program.
        prior=np.where(b.valid,s,-np.inf)
        mass=np.exp(prior-np.where(b.valid,s,-1.e30).max(1,keepdims=True))
        s=(b.eq.mean(axis=1)*mass[:,None,:]).sum(-1)
    return np.where(b.valid,s,-np.inf).argmax(1)
def additions(b):
    t=b.t;m=len(b.tag);a={};full={}
    for one,key in [(True,'one'),(False,'multi')]:
        choices=menu(b.valid[:b.n],b.eq[:b.n],one)
        c,d,z=select(choices,t)
        a[key+'_robust']=dict(rule=c);a[key+'_safe']=dict(rule=d)
        full[key]=z
    a['count']=dict(id=int(t.lo.sum(0).argmax()))
    a['rate']=dict(id=int((t.lo.sum(0)/(t.lo==t.hi).sum(0).clip(1)).argmax()))
    seq=''.join(map(str,range(m)))
    a['first']=dict(rule='first'+seq);a['vote']=dict(rule='vote'+seq)
    if 'M'in b.tag:a['voteM']=dict(rule='vote2'+seq.replace('2',''))
    return a,full
def cell(s,tag,r,w,body):
    fits={};coverage={};bounds={}
    panel={v:make(s,v,tag,r,w,body)for v in VER}
    for v,b in panel.items():
        learned={method:fit(b,method)for method in METHODS}
        a,bounds[v]=additions(b)
        fits[v]={**a,**learned}
        coverage[v]={}
        for key in ('all','oldpass','oldfail'):
            t=b.t;y=t.y
            mask=np.ones(b.n,bool)if key=='all'else (y==int(key=='oldpass'))
            coverage[v][key]=dict(n=int(mask.sum()),valid=t.valid[mask].sum(0).tolist(),known=(t.lo[mask]==t.hi[mask]).sum(0).tolist(),
                wins=t.lo[mask].sum(0).tolist(),allknown=int((t.lo[mask]==t.hi[mask]).all(1).sum()))
        print('fit',s,v,tag,coverage[v]['all'],flush=True)
    choices={}
    for v,b in panel.items():
        choices[v]={}
        for origin in fits:
            choices[v][origin]={k:deploy(b,k,z).tolist()for k,z in fits[origin].items()}
    return dict(fits=fits,choices=choices,coverage=coverage,bounds=bounds)
def run(s):
    r=observed(s);w=public()
    body={v:trusted(s,v)for v in VER}
    z={tag:cell(s,tag,r,w,body)for tag in PANELS}
    assert not result(s).exists()
    print('ready',s,write(result(s),dict(files={p.name:sha(p)for p in files(s)},panels=z)))
if __name__=='__main__':run(sys.argv[1])
