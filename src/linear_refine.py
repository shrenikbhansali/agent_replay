"""Alternative conic formulations, directly in terms of observed supports."""
from linear_sdp import *

def bounded(v):
    return max(.0002,v)

def primal(U,V,items,W,scale,unbiased):
    d,r=items[0][1].shape;h=items[0][2].shape[1]
    k=len(items);W=W/math.sqrt(scale)
    p=cp.Variable(k,nonneg=True);value=cp.Variable(nonneg=True)
    cons=[cp.sum(p)==1]
    allD=[];charges=[]
    for i,(j,B,N,vol)in enumerate(items):
        H=V[list(j)]
        F=W@U[list(j)].T
        D=cp.Variable((d,r))
        C=cp.Variable((r,r),symmetric=True)
        cons.extend([D@H.T==-p[i]*F,cp.bmat([[p[i]*np.eye(d),D],[D.T,C]])>>0])
        allD.append(D);charges.append(C)
    cons.append(value*np.eye(r)-sum(charges)>>0)
    if unbiased:cons.append(sum(allD)==0)
    prob=cp.Problem(cp.Minimize(value),cons)
    solver,status=solve(prob)
    pp=np.maximum(0.,p.value);pp/=pp.sum()
    p0=np.array([w for j,B,N,w in items])
    base=np.stack([W@B for j,B,N,w in items])
    if h:
        null=np.stack([N@N.T for j,B,N,w in items])
        proj=np.stack([a.value for a in allD])@null
        proj[pp<1e-10]=0.
        proj/=np.maximum(1e-20,pp)[:,None,None]
        ans=[]
        for threshold in [0,1e-9,1e-8,1e-7,1e-6,1e-5]:
            weight=pp.copy();weight[weight<threshold]=0;weight/=weight.sum()
            # Repair support and mean. Very small positive smoothing
            # protects the span of the free correction directions.
            for alpha in [1e-11,1e-8,1e-5]:
                pr=(1-alpha)*weight+alpha*p0
                D=(base+proj)
                if unbiased:
                    avg=np.einsum('k,kij->ij',pr,D)
                    A=np.einsum('k,kij->ij',pr,null)
                    D=D-np.linalg.solve(A,avg.T).T@null
                bias=np.linalg.norm(np.einsum('k,kij->ij',pr,D))
                if unbiased and bias>1.e-7:continue
                risk=np.linalg.eigvalsh(np.einsum('k,kij,kil->jl',pr,D,D))[-1]
                ans.append((risk,bias,threshold,alpha))
        best,bias,thr,alpha=min(ans)
    else:
        if unbiased:
            G=np.vstack([np.ones(k),base.reshape(k,-1).T])
            c=np.r_[1,np.zeros(d*r)]
            pp+=np.linalg.lstsq(G,c-G@pp,rcond=1e-10)[0]
            delta=max(0,np.max(-pp/p0))+1e-12
            pp=(pp+delta*p0)/(1+delta)
        best=np.linalg.eigvalsh(np.einsum('k,kij,kil->jl',pp,base,base))[-1]
        bias=np.linalg.norm(np.einsum('k,kij->ij',pp,base));thr=alpha=0
        if unbiased:assert bias<1.e-7
    return dict(p_value=value.value*scale,p_status2=status,p_method=solver,upper=best*scale,
                error=bias,trim=thr,volume_mix=alpha)

def posterior(U,V,items,W,scale,unbiased):
    d,r=items[0][1].shape;h=items[0][2].shape[1]
    q=r-h;W=W/math.sqrt(scale)
    T=cp.Variable((r,r),symmetric=True)
    lam=cp.Variable((d,r))if unbiased else np.zeros((d,r))
    obj=cp.Variable()
    cons=[T>>0,cp.trace(T)==1.]
    for j,B,N,vol in items:
        A=V[list(j)];F=W@U[list(j)].T
        Z=cp.Variable((d,q))
        Q=cp.Variable((d,d),symmetric=True)
        side=lam+Z@A
        cons.extend([cp.bmat([[T,side.T],[side,Q]])>>0,2*cp.sum(cp.multiply(Z,F))-cp.trace(Q)>=obj])
    prob=cp.Problem(cp.Maximize(obj),cons)
    solver,status=solve(prob)
    l=lam.value if unbiased else lam
    t0=T.value
    lower=[]
    for e in [1e-12,1e-10,1e-8,1e-6]:
        t=t0+max(e,e-np.linalg.eigvalsh(t0)[0])*np.eye(r)
        c=t.trace();t/=c;a=l/c
        ys=[]
        for j,B,N,w in items:
            D=W@B
            v=(D@t*D).sum()+2*np.sum(a*D)
            if h:
                g=(D@t+a)@N
                v-=np.trace(g@np.linalg.solve(N.T@t@N,g.T))
            ys.append(v)
        lower.append((min(ys),e))
    val,e=max(lower)
    return dict(d_value=obj.value*scale,d_status2=status,d_method=solver,lower=val*scale,eps=e)

def main(k):
    output=[]
    for x in io.csv_rows(io.RES/f'linear/sdp{k}.csv'):
        n,d,s=map(int,[x['n'],x['d'],x['s']])
        un=bool(int(x['unbiased']))
        U,V=frames(x['kind'],n,d,int(x['seed']))
        W=np.eye(d) if x['loss']=='identity'else np.diag(np.geomspace(1.,0.1,d))
        items=kernel(U,V,n-s)
        scale=bounded(float(x['primal']))
        a=primal(U,V,items,W,scale,un)
        b=posterior(U,V,items,W,scale,un)
        ub=min(float(x['max_risk']),a['upper'])
        lb=max(float(x['bayes']),b['lower'])
        gap=ub-lb
        assert gap>-1.e-6 and lb<=float(x['bound'])+1.e-6
        row=dict(**x,**a,**b,upper2=ub,lower2=lb,width=gap)
        print(x['kind'],n,d,s,un,x['loss'],x['gap'],ub,lb,gap,flush=True)
        output.append(row)
    io.write(f'linear/refine{k}.csv',output)

if __name__=='__main__':main(int(sys.argv[1]))
