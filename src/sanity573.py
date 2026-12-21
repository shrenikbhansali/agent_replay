"""Preflight with warm development state. No longitudinal evaluation outcomes."""
import sqlite3,sys,os,time
import online570 as live
import compare572 as report
import spend567 as sp
from online570 import revisit,field,DS,own,flow,deploy,ROOT,load,hx,src,up,np
def dry(m,w,job):
    own.prepare()
    a=revisit.config(m,'1','I',w,'F',job,'23')
    wt,program,mem,pin=revisit.install(a)
    assert revisit.pins(m)['files']['src/own560.py']
    for d in DS:
        # Reconstruct cases for an artificially repeated first step and verify the two ways of omitting it.
        router=revisit.Masked(d,program[d],mem[d],True)
        examples=mem[d][:3]
        router.omissions=list(range(len(examples)));router.ids={}
        history=[[]for v in examples]
        for i,g in enumerate(examples):
            v=g['steps'][0];s=flow.core.state(v['obs'],v['menu'],0,False)
            desc=router.describe(d,g['goal'],s,history[i])
            router.propose(router.rules,desc)
            assert i in router.tested and router.ids[id(history[i])]==i
        print('masked',d,len(router.tested))
    print('sealed warm',pin['net'][:12])
    attrs=live.trend.truth()[0]
    for order in 'IBR':
        for stages in ([6],range(1,7),range(2,7)):
            for d in DS:
                keys=live.axis(d,order,stages)
                for level in (False,True):assert len(set(live.trend.labels(d,attrs,keys,level)))>1
    cols=len(live.FIELDS)
    fake={d:dict(X=np.zeros((4,cols)),Y=np.ones((4,cols)))for d in DS}
    result=live.contrast(fake,[('X','Y')],{d:live.trend.plan([0,0,1,2],7)for d in DS},1)
    assert all(abs(x['estimate']+1)<1e-10 and abs(x['lo']+1)<1e-10 and abs(x['hi']+1)<1e-10 for x in result)
    assert len(live.totals(fake,1))==8
    hist,pin=sp.lock_u(a)
    for i in range(1,7):
        block=up.block_at(a,i);rows,data=up.variables(block)
        from_u=load(hist/str(i)/'selected.json')
        for v in 'VJ':
            b=sp.config(m,'1','I',v,w)
            order,chosen=sp.samples(b,i,rows)
            assert len(order)==b.factor*48
            for key,x in chosen.items():
                u=from_u[key]['keys']
                assert x['keys'][:len(u)]==u
            if v=='J':
                policies=sp.fit(b,block,data,None)
                for d,q in policies.items():assert deploy.choose(q,'D')==deploy.choose(q,'S')
    x=field.config('spend',m,'1','I','V','123','V','123','D','111222333')
    assert field.panel.dest(x)==field.dest(x)and field.panel.loc(x,'123').name==field.tag(x)+'_123'
    print('checked',m,len(sp.pins(m)),len(field.pins(m)['files']),len(result))
if __name__=='__main__':
    os.umask(0o077);dry(*sys.argv[1:])
