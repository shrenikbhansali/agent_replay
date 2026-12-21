"""347. Compare information routing, partial refitting, and intervention on terminal states."""
from orderfit import prepared,ROOT,sm,sc,replace,files as base,name as oldname,sha,read,write,digest,restore,variants,Server,fit,parameters
from routefit import slot,learn
import os,sys,time,numpy as np,torch,gc
from types import SimpleNamespace as NS
def files():return base()+[ROOT/'src'/'ordercheck.py',ROOT/'src'/'mixorder.py',ROOT/'notes'/'347_complement_pre.md']
def name(m,a,t):return 'mix347_'+m+'_'+a+'_'+t
def origin(m,a,t):
    d,=[d for d in (ROOT/'runs').glob(oldname(m,a,t)+'_*')if (d/'complete.json').exists()]
    meta=read(d/'complete.json')
    assert meta['tag']==t and meta['m']==m and meta['a']==a
    h=read(d/'hashes.json')
    for p in base():assert sha(p)==h[p.name]==sha(d/'code'/p.name)
    return d,meta
def reference(d,z):
    pre=z['extra']['BP'];assert 'alias'not in pre
    A=sc.state(d,'BP',pre)
    B=sc.state(d,'full',z['cases']['full']['stages'][-1])
    return A,B
def coordinates(agent,item,scale):
    b=agent.b
    w,r,g,t,m=scale
    vals={'w':(item['w'][1]-item['w'][0])*(b.cfg['w']/w)**.5,
        'r0':item['r0']*(b.cfg['nodes']/r)**.5,'r1':item['r1']*(b.cfg['edges']/r)**.5,
        'g':item['g']/g**.5,'t':item['t']/t**.5,'m':b.R.T@item['m']/m**.5}
    ans={k:agent.f(v)for k,v in vals.items()}
    # Confirm inversion without looking at a development response.
    for k,v in parameters(agent,ans,b.n,scale).items():
        assert abs(v-item[k]).max()<1.e-6
    return ans
def mixture(h,current,mask):
    return {k:(current[k]if mask[slot(k)]=='1'else h[k])for k in h if k!='trace'}
def partial(agent,p,y,mask,anchor,scale):
    base_take=sm.take
    def objective(model,A,Y,n,v,scale,k,other):
        z=mixture(anchor,v,mask)
        val,record=base_take(model,A,Y,n,z,scale,k,other)
        zeros=sum(q.square().sum()*.5 for m,q in v.items()if mask[slot(m)]=='0')
        return val+zeros,record
    with replace(sm,take=objective):
        v,trace=fit(agent,p,y,scale,'bit',steps=60)
    assert all(float(u.abs().max())==0. for k,u in v.items()if mask[slot(k)]=='0')
    return mixture(anchor,v,mask),trace
def subsets():return ['100','010','110']
def run(m,a,t):
    from lmcore import make_run,meta,now
    begin=now();src,history=origin(m,a,t)
    d=make_run(name(m,a,t),NS(m=m,a=a,t=t),files())
    with prepared(a,t)as ids:
        agent=Server(m,a);b=agent.b
        assert digest(ids)==history['order']and b.cert==history['base']
        p,y=restore(src,history,'full')
        assert list(p)==ids
        scale=variants()['full'][1]
        h,B=[coordinates(agent,v,scale)for v in reference(src,history)]
        results={};policies={}
        def commit(key,v):
            plan=agent.propose(v,b.n,b.total,scale)
            policies[key]=write(d/(key+'.json'),plan)
        for key,v in [('BP',h),('full',B)]:
            commit(key,v)
            assert policies[key]==history['extra'if key=='BP'else'cases'][key]['dev']
        for mask in subsets():
            commit('swap'+mask,mixture(h,B,mask))
            for which,fun in [('routed',learn),('fixed',partial)]:
                key=which+mask
                start=now()
                v,trace=fun(agent,p,y,mask,h,scale)
                state=parameters(agent,v,b.n,scale)
                f=d/(key+'_state3.npz')
                np.savez_compressed(f,**state,trace=trace)
                commit(key,v)
                if which=='routed':commit('reset'+mask,mixture(h,v,mask))
                results[key]=dict(mask=mask,which=which,idx=3,state=sha(f),loss=float(trace[-1,0]),gradient=float(trace[-1,1]),
                    steps=len(trace),wall=now()-start)
                print('trained',m,a,t,key,round(trace[-1,0],4),round(trace[-1,1],3),round(now()-begin,2),flush=True)
    meta(d/'complete.json',dict(m=m,a=a,t=t,job=os.environ['SLURM_JOB_ID'],source=sha(src/'complete.json'),
        states=results,plans=policies,elapsed=now()-begin,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',m,a,t,round(now()-begin,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3);torch.manual_seed(347)
    for t in sys.argv[3:]:
        run(*sys.argv[1:3],t)
        gc.collect();torch.cuda.empty_cache()
