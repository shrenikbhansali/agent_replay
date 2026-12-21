"""Finite-world robust edits on six real solution procedures. Task outcomes are used only in the simulator."""
import sys,numpy as np,json,itertools
from collections import defaultdict
from solver_data import OUT,read,path,hashid
from solver_report import collect,csvout,ROLES
from lesson_binary import states,edge_price,solve,check_flow,cue,design
from lesson_flow import topology,flat,pl,margins

def collect_outcomes(m,split):
    ids,grid,jobs=collect(split,m,'g1')
    truth=read(path(split,'keys'))
    out=dict(keys=ids)
    for field,fn in [('hit',lambda z,t:z['pred']==t),('parse',lambda z,t:z['pred']is not None),
                     ('short',lambda z,t:z['eos']and len(z['ids'])<=64),('tokens',lambda z,t:len(z['ids'])),
                     ('input',lambda z,t:z['inp'])]:
        out[field]=np.array([[fn(grid[k,u],truth[k])for u in ROLES]for k in ids])
    return out
def signal(d,rule):
    return d[rule].astype(int)if rule!='static'else np.zeros_like(d['hit'],int)
def get_value(d,goal):
    y=d['hit']
    n=y.shape[1]
    tool=np.array([r in ('calc','ledger')for r in ROLES])
    if goal=='tool':value=tool[None,None,:]
    if goal=='quick':value=d['short'][:,None,:]
    if goal=='repair':
        prior=topology(n)[2]
        passed=d['parse']&~d['hit']
        prior_tool=(passed&tool)@prior.T
        prior_text=(passed&~tool)@prior.T
        value=np.where(tool[None,None,:],prior_text[:,:,None],prior_tool[:,:,None])
    return y[:,None,:]*value
def measure(policy,obs,rule,goal):
    x=obs['hit'];n=x.shape[1]
    q=1 if rule=='static'else 2
    state=design(signal(obs,rule),q)
    u,a=topology(n)[4:6]
    alive=((x@topology(n)[1])[:,None]&u[None,:])==0
    weight=policy[state[:,u],a]*alive
    price=get_value(obs,goal)
    val=(weight*np.broadcast_to(price,(len(x),1<<n,n))[:,u,a]).sum(1)
    prob=(weight*x[:,a]).sum(1)
    assert np.allclose(prob,x.any(1))
    return np.stack([val,weight.sum(1),(weight*obs['tokens'][:,a]).sum(1),(weight*obs['input'][:,a]).sum(1)],1)
def run(m):
    print(m,'cue',cue())
    fit,test=collect_outcomes(m,'pilot'),collect_outcomes(m,'init')
    y=fit['hit']
    n=y.shape[1]
    spent=fit['tokens'].mean(0)
    rows=[];details=[];store={}
    for source in ('uniform','strong'):
        ref=flat(n)if source=='uniform'else pl(np.exp(4*fit['hit'].mean(0)))
        for constraint in ('unit','nominal'):
            costs=spent if constraint=='nominal'else None
            for goal in ('tool','quick','repair'):
                prior=measure(ref,test,'static',goal)
                for mode in ('static','parse','short'):
                    q=1 if mode=='static' else 2
                    score=edge_price(y,signal(fit,mode),get_value(fit,goal),q)
                    up=solve(score,ref,q,costs)
                    down=solve(-score,ref,q,costs)
                    err=max(max(check_flow(f,ref,q,costs))for f in (up,down))
                    for f in (up,down):
                        assert abs((score*f).sum()-measure(f,fit,mode,goal)[:,0].mean())<1.e-8
                    plus=measure(up,test,mode,goal)
                    minus=measure(down,test,mode,goal)
                    assert np.max(abs(plus[:,1]-prior[:,1]))<1.e-8
                    assert np.max(abs(plus[:,1]-minus[:,1]))<1.e-8
                    tag=dict(model=m,reference=source,constraint=constraint,goal=goal,rule=mode)
                    for i,k in enumerate(test['keys']):
                        details.append(dict(**tag,uid=k,up=plus[i,0],down=minus[i,0],base=prior[i,0],attempts=prior[i,1],
                                 up_tokens=plus[i,2],down_tokens=minus[i,2],base_tokens=prior[i,2]))
                    label='_'.join(tag.values())
                    store[label]=np.stack([up,down])
                    rows.append(dict(**tag,n=len(plus),up=plus[:,0].mean(),down=minus[:,0].mean(),base=prior[:,0].mean(),
                       gap=(plus-minus)[:,0].mean(),estimate=((up-down)*score).sum(),attempts=prior[:,1].mean(),
                       up_tokens=plus[:,2].mean(),down_tokens=minus[:,2].mean(),base_tokens=prior[:,2].mean(),
                       up_input=plus[:,3].mean(),down_input=minus[:,3].mean(),base_input=prior[:,3].mean(),error=err))
                    if constraint=='unit':
                        print(label,*(round(rows[-1][k],5)for k in ('attempts','base','up','down','gap','estimate')),flush=True)
    csvout(OUT/f'binary254_{m}_cases.csv',details)
    csvout(OUT/f'binary254_{m}_summary.csv',rows)
    np.savez_compressed(OUT/f'binary254_{m}_programs.npz',**store)
    print('verified',m,len(details),max(r['error']for r in rows))
if __name__=='__main__':run(sys.argv[1])

