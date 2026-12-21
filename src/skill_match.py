"""Study 282. Matched practice / stopped log / address and the exact optimal range.

New log-conditioned controller experiments are confined to development. On the 272 test this
script verifies a numerical identity and a sensitivity check only, with no optimization.
"""
from api_balance import X,Y
from api_law import logs,N
from api_plan import planfile,organize
from api_held import prefix
from api_replay import state
from api_seeds import identify,SEEDS
from api_policy import estimates,CONTEXT
from api_data import ROOT,OUT,fn,sha,read,accepted
from api_report import save,paired
from api_bank import load_calls
import numpy as np,sys,itertools,csv
from functools import lru_cache
def context(q):
    # [..., operation, four aids]. Output [..., page pattern, key].
    i=q[...,0,:];j=q[...,1,:]
    return np.stack([i[...,X+2]*j[...,Y],i[...,X]*j[...,Y+2]],axis=-1)
def context_tokens(q):
    i=q[...,0,:];j=q[...,1,:]
    return np.stack([i[...,X+2]+j[...,Y],i[...,X]+j[...,Y+2]],axis=-1)
@lru_cache(None)
def law(hit,i,j):
    # The row k is joint mass of observed length k+1 and the page pair.
    z=[]
    for bits,mass in logs(hit)[:2]:
        states=bits[:,i]*1+2*bits[:,j]
        joint=4*(bits.sum(1).astype(int)-1)+states
        z.append(np.bincount(joint,mass,minlength=N*4).reshape(N,4))
    rows=np.array(z)
    assert np.allclose(rows.sum(-1),1/N)
    assert np.allclose((rows[0]-rows[1])@X,0) and np.allclose((rows[0]-rows[1])@Y,0)
    return rows
def direct(sign,laws):
    # [request, practice W, length, page pair, first/second key]. sign +1 and -1.
    p,q=laws[:,0],laws[:,1]
    r=(p+q)[:,None,:,:]/8
    t=sign*(p-q)[:,None,:,:]*(Y-X)*np.array([-1.,1.])[None,:,None,None]/8
    return np.stack([r+t,r-t],axis=-1)
def certify(plus,minus):
    assert np.allclose(plus.sum((1,2,3,4)),1.)and np.allclose(minus.sum((1,2,3,4)),1.)
    assert np.min(plus)>=-1.e-10 and np.min(minus)>=-1.e-10
    change=plus-minus
    for ax in (1,3,4):
        assert np.allclose(change.sum(ax),0)
def response(v,arms):
    return np.sum(arms*v[:,:,None,:,:],axis=(1,2,3,4))
def parity(v):
    d=v[...,0]-v[...,1]
    return d[...,1]-d[...,2]
def diagnostic(laws,v):
    # Compare by direct evaluation of all 2x2x2 assignments before simplifying.
    full=laws.sum(axis=2)
    delta=full[:,0,3]-full[:,1,3]
    assert np.allclose(full[:,0]-full[:,1],delta[:,None]*np.array([1,-1,-1,1]))
    def gap(lam):
        key=(1+lam*(Y-X))*.5
        g=key*v[:,:,:,0]+(1-key)*v[:,:,:,1]
        return ((full[:,0]-full[:,1])[:,None,:]*g).sum(2)
    a=gap(1)-gap(0)
    z=.5*delta[:,None]*parity(v)
    assert np.allclose(a,z)and np.allclose(a,gap(0)-gap(-1))
    diff=a[:,1]-a[:,0]
    plus,minus=[direct(w,laws)for w in (1,-1)]
    certify(plus,minus)
    pa=response(v,plus);pb=response(v,minus)
    assert np.allclose(diff,2*(pa-pb))
    return dict(D=diff,plus=pa,minus=pb,delivered=pa-pb,random=(pa+pb)/2,
                direct=(parity(v)[:,1]-parity(v)[:,0])/4,delta=delta,clean=(abs(delta-.25)<1.e-8)*1.)
def median(p,advantages):
    assert p.ndim==3 and advantages.shape==(len(p),4)
    v=advantages[:,None,:]
    mid=p.sum(2)/2
    assert np.min(mid)>0
    # Weighted median by increasing advantage. Slot index is deterministic in case of a tie.
    ix=np.argsort(advantages,axis=1,kind='stable')[:,None,:]
    partial=np.take_along_axis(p,ix,axis=2).cumsum(2)
    cut=(partial+1.e-11>=mid[:,:,None]).argmax(2)
    a=np.take_along_axis(ix,cut[:,:,None],axis=2)
    level=np.take_along_axis(v,a,axis=2)
    t=np.sign(v-level).astype(float)
    amount=(p*t).sum(2,keepdims=True)
    tied=p*(v==level)
    t-=(v==level)*amount/tied.sum(2,keepdims=True)
    assert np.max(abs(t))<=1+1.e-7 and np.allclose((p*t).sum(2),0)
    assert np.allclose((p*t*v).sum(2),(p*abs(v-level)).sum(2))
    return t
def tilt(p,t):
    base=p[:,None]/4
    delta=t[:,None]*np.array([-1,1])[None,:,None,None]
    return np.stack([base*(1+delta),base*(1-delta)],axis=4)
def develop(laws,obs,estimate):
    p=laws.mean(1)
    def utility(v):
        d=v[...,0]-v[...,1]
        return d[:,1]-d[:,0]
    out={}
    for lab,val in [('oracle',utility(obs)),('audit',utility(estimate)),
                    ('default',np.tile(X-Y,(len(obs),1)))]:
        t=median(p,val)
        plus=tilt(p,t);minus=tilt(p,-t)
        certify(plus,minus)
        a=response(obs,plus);b=response(obs,minus)
        out[lab+'_odd']=a;out[lab+'_even']=b;out[lab+'_diff']=a-b
    assert np.min(out['oracle_diff']-abs(out['audit_diff']))>=-1.e-9
    assert np.min(out['oracle_diff']-abs(out['default_diff']))>=-1.e-9
    regret=out['oracle_diff']-out['audit_diff']
    b=abs(utility(obs)-utility(estimate))
    assert np.all(regret<=(p*b[:,None]).sum((1,2))+1.e-8)
    return out
def compare(laws,actual,token_in,token_out):
    v=context(actual)
    stats=diagnostic(laws,v)
    for k,t in [('input',token_in),('generated',token_out)]:
        c=context_tokens(t)
        stats[k+'_diff']=response(c,direct(1,laws))-response(c,direct(-1,laws))
    assert np.max(abs(stats['input_diff']))<1.e-8
    return v,stats
def rowstable(split,order,ys,meta):
    stack=[]
    for (u,r),entry in zip(meta.items(),order.values()):
        ranks=organize(entry['orders']['olmo7'])
        h,i,j=map(ranks.index,(ys[u],*r['index']))
        assert i==1 and j==2
        stack.append(law(h,i,j))
    return np.array(stack)
def alternative(x,y,meta,log):
    # Vary how a duplicate default completion is decoded. The policy always spends one read.
    d=ROOT/'runs'/log['job']
    stats,rr=load_calls(d)
    assert stats==log['stats']
    reps={(r['uid'],r['policy']):r['response']for r in rr}
    array=np.array([r['calls']for r in meta.values()])
    alt=array[:,:,:,0].copy();flags=0
    for ix,(u,r)in enumerate(meta.items()):
        expected={h['name']:h['arguments']for h in y[u]['answer']}
        for op,j in enumerate(r['index']):
            name=x[u]['tools'][j]
            for k,c in enumerate(CONTEXT):
                rep=reps[f'{u}-{j}',c]
                value=int(name in expected and accepted(rep,expected[name]))
                if k<2:assert alt[ix,op,k]==value
                flags+=int(value!=alt[ix,op,k])
                alt[ix,op,k]=value
    assert flags<=log['changed']
    return alt,flags
def verifyall(m,split):
    assert split in ('dev','confirm')
    full=read(fn(split,'tasks'));y=read(fn(split,'y'))
    raw=read(planfile(split))
    order=raw['plan']
    assert raw['tasks']==sha(fn(split,'tasks'))and list(full)==list(order)
    hits={u:full[u]['tools'].index(y[u]['first'])for u in full}
    rows=[];seedwise=[];allseeds=[];ids=None
    seeds=[268]if split=='dev'else list(SEEDS)
    if split=='confirm':
        done=OUT/f'test272_confirm_primary_m{m}_records.npz'
        bench=np.load(done)
        assert list(bench['uid'])==list(full)
    for seed in seeds:
        true=[];cost=[];predicted=[];alt=[]
        for method in ['visible','pair']:
            code=identify(str(m)+'-'+method+'-'+str(seed))
            log=read(OUT/(prefix(code,3,split)+'.json'))
            meta=log['observations']
            idx=[(u,r['group'],tuple(r['names']))for u,r in meta.items()]
            if ids is None:ids=idx
            assert idx==ids
            true.append(np.array([v['calls']for v in meta.values()]))
            if split=='dev':
                _,bank,passed=state(code,3)
                learn,_=estimates(bank,passed,read(fn('all','pages')))
                predicted.append(np.array([[learn[k]for k in names]for u,g,names in ids]))
            else:
                ab,n=alternative(full,y,meta,log)
                alt.append(ab)
                print(m,seed,method,'null changed',log['changed'],'grade changed',n,'/',log['missing'],flush=True)
        laws=rowstable(split,order,hits,meta)
        inp=np.stack(true,1)
        v,stats=compare(laws,inp[...,0],inp[...,1],inp[...,2])
        if split=='dev':
            stats.update(develop(laws,v,context(np.stack(predicted,1))))
            assert np.all(stats['oracle_diff']>=abs(stats['delivered'])-1e-8)
        else:
            i=list(bench['seeds']).index(seed)
            a,b=[list(bench['policies']).index(k)for k in ('visible','pair')]
            z=list(bench['columns']).index('address')
            rep=bench['records'][b,i,:,z]-bench['records'][a,i,:,z]
            assert np.allclose(rep,stats['D'])
            other=diagnostic(laws,context(np.stack(alt,1)))
            stats.update(duplicate_D=other['D'],duplicate_change=other['D']-stats['D'])
        for k,x in stats.items():seedwise.append(dict(size=m,split=split,seed=seed,metric=k,mean=float(x.mean())))
        allseeds.append(np.stack(list(stats.values()),1))
    # Average seeds within each request before resampling unordered tool pairs.
    val=np.mean(allseeds,0);lo,hi=paired(val,[g for _,g,_ in ids])
    for j,k in enumerate(stats):
        row=dict(size=m,split=split,metric=k,mean=float(val[:,j].mean()),lo=lo[j],hi=hi[j])
        rows.append(row)
        print(m,split,k,*[round(row[t],6)for t in ('mean','lo','hi')],flush=True)
    pref='parity282_'+split+'_'+str(m)+'_'
    for k,v in [('summary',rows),('seeds',seedwise)]:save(OUT/(pref+k+'.csv'),v)
def test():
    laws=np.stack([law(h,1,2)for h in range(8)])
    rng=np.random.default_rng(282)
    for _ in range(30):
        bits=rng.integers(0,2,(8,2,2,4))
        v=context(bits);s=diagnostic(laws,v)
        perf=develop(laws,v,context(rng.uniform(size=bits.shape)))
        assert np.all(perf['oracle_diff']>=abs(s['delivered'])-1.e-8)
    print('checked 240 laws, all possible hits and numerical dominance',flush=True)
if __name__=='__main__':
    test()
    for m in sys.argv[2:]:verifyall(m,sys.argv[1])

