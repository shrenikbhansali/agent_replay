"""Deploy a precomputed controller on graded calls. Compile every choice independently of test feedback."""
import sys,numpy as np
from collections import Counter
from api_policy import estimates,compile_actions,INDICES,CHOICES,CONTEXT
from api_data import OUT,read,fn
from api_held import get,agent
from api_replay import proof
from api_plan import planfile
from api_report import paired,save
from api_factor import sensitivity
from api_law import compact,transform
def history(origin,t):
    info=read(proof(origin))
    meta=info['states'][t]
    return {u:info['bank'][u]for u in meta['approved']},meta['audit'],meta
def forecast(origin,source,acts):
    pages=read(fn('all','pages'))
    bank,audit,status=history(origin,source)
    est,freq=estimates(bank,audit,pages)
    return {u:compile_actions(names,est,freq)for u,names in acts.items()}
def decisions(code,t,split,guide):
    plan=read(planfile(split))['plan']
    q=read(fn(split,'tasks'))
    acts={u:tuple(x['tools'][j]for j in plan[u]['orders'][guide][1][:2])for u,x in q.items()}
    bytime={s:forecast(code,s,acts)for s in sorted({0,max(0,t-1),t})}
    out={}
    for u in acts:
        policy=dict(bytime[t][u])
        for stage,src in [('frozen',0),('lag',max(0,t-1))]:
            for k in ('pick','split','joint','rare_cross'):policy[stage+'_'+k]=bytime[src][u][k]
        out[u]=(acts[u],policy)
    return out
def stopped(x,z,weights):
    # Co-observation policies versus one recall from an archive. Every arm has a choice constrained by page availability.
    ok=x[:,:,0]
    plain=np.outer(ok[1],ok[0]).reshape(-1)
    fixed=plain[[0,1,4,5]]
    # If both missing, retrieve the first. If one missing, retrieve for that one only.
    recall=plain[[2,9,6,5]]
    # If both missing retrieve the second. Fair average random tie on the two forecasts.
    alt=plain[[8,9,6,5]]
    choose=(recall+alt)*.5
    advanced=transform(z,0,'one')
    out={}
    for k,v in [('bare',z@fixed),('extra',advanced@fixed),('onecache',z@choose)]:
        out.update({k+'_together':v[0],k+'_apart':v[1],k+'_delta':v[0]-v[1]})
    out['page_first']=fixed[1]
    out['cache_first']=recall[0]
    out['joint_together']=compute_after(z[0],plain,weights)
    out['joint_apart']=compute_after(z[1],plain,weights)
    return out
def compute_after(probs,vals,weights):
    # Apply a planned retrieval even if its page is also present. No additional paid page after stopping.
    v=0
    for k,(doc,m)in enumerate(CHOICES):
        if not weights[k]:continue
        use=[(s%2)+2*int(m==1)+4*((s//2)+2*int(m==2)) for s in range(4)]
        v+=weights[k]*(probs@vals[use])
    return v
def details(code,t,split='dev',guide='olmo7'):
    plans=decisions(code,t,split,guide)
    values=get(code,t,split,guide)['observations']
    plan=read(planfile(split))['plan']
    data=read(fn(split,'tasks'));y=read(fn(split,'y'))
    bank,audit,stat=history(code,t)
    freq=Counter(i['name']for i in bank.values())
    rows=[];resource=[]
    for u,(names,policy)in plans.items():
        r=values[u]
        assert tuple(r['names'])==names
        order=plan[u]['orders'][guide]
        x=np.array(r['calls'],float)
        a=x[0,INDICES[0]];b=x[1,INDICES[1]]
        payoff=a[:,0]*b[:,0]
        assert payoff.max()<=r['ok']
        cst=a[:,1:]+b[:,1:]
        pages=[int(doc!=0)for doc,m in CHOICES]
        memory=[int(m>0 and freq[names[m-1]]>0)for doc,m in CHOICES]
        perf={k:w@payoff for k,w in policy.items()}
        for k,w in policy.items():
            inp,gen=w@cst
            resource.append(dict(source=code,t=t,uid=u,policy=k,success=perf[k],new_pages=w@pages,
                     retrieval=w@memory,input=inp,generated=gen))
        perf['oracle']=float(max(payoff));perf['twopages']=x[0,1,0]*x[1,1,0]
        perf['tworeads']=x[0,2,0]*x[1,2,0]
        perf['unlimited']=x[0,3,0]*x[1,3,0]
        perf['allactions']=x[0,:,0].max()*x[1,:,0].max()
        perf['changed']=float(np.argmax(policy['joint'])!=np.argmax(policy['frozen_joint']))
        hit=data[u]['tools'].index(y[u]['first'])
        z=compact(order,hit,*r['index'])
        perf.update(stopped(x,z,policy['joint']))
        rows.append(dict(uid=u,group=r['group'],held=r['held'],reused=r['reused'],**perf))
    return rows,resource
def analyze(rows,scope='all'):
    keys=[k for k in rows[0]if k not in ['uid','held','reused','group']]
    x=np.array([[r[k]for k in keys]for r in rows])
    groups=[r['group']for r in rows]
    means=dict(scope=scope,n=len(rows),groups=len(set(groups)),**dict(zip(keys,x.mean(0))))
    contrasts=[('joint',i)for i in ['shuffle','rare_cross','cold_cross','cross','independent','split','pick',
                  'frozen_joint','lag_joint','twopages','none','unlimited','oracle']]+[
                  ('pick','rare'),('pick','uniform'),('split','shuffle'),('split','rare_cross'),
                  ('bare_together','bare_apart'),('onecache_together','onecache_apart'),
                  ('extra_together','extra_apart'),('onecache_delta','bare_delta')]
    dif=np.stack([x[:,keys.index(p)]-x[:,keys.index(q)]for p,q in contrasts],axis=1)
    lo,hi=paired(dif,groups)
    sl,sh=sensitivity(dif,groups)
    diffs=[dict(scope=scope,n=len(rows),first=p,ref=q,gap=dif[:,i].mean(),lo=lo[i],hi=hi[i],slo=sl[i],shi=sh[i])
          for i,(p,q)in enumerate(contrasts)]
    return means,diffs
def run(ids,split,tag):
    summary=[];diffs=[];raw=[];costs=[]
    for lab in ids:
        model,ts=lab.split('@')
        code=agent(model)
        for t in map(int,ts):
            rows,cost=details(code,t,split)
            desc=dict(model=model,t=t)
            raw.extend(dict(**desc,**r)for r in rows)
            for pol in dict.fromkeys(v['policy']for v in cost):
                values=[v for v in cost if v['policy']==pol]
                costs.append(dict(**desc,policy=pol,**{k:np.mean([v[k]for v in values])for k in
                     ('success','new_pages','retrieval','input','generated')}))
            for subset,s in [('all',rows),('seen',[r for r in rows if not r['held']]),('held',[r for r in rows if r['held']]),
                             ('novel',[r for r in rows if not r['reused']])]:
                means,pairs=analyze(s,subset)
                summary.append(dict(**desc,**means));diffs.extend(dict(**desc,**r)for r in pairs)
                if subset=='all':
                    print(model,t,*(round(means[k],4)for k in ('none','twopages','tworeads','shuffle','rare_cross','joint','frozen_joint','oracle',
                           'bare_delta','onecache_delta','changed')),flush=True)
    for what,values in [('summary',summary),('contrasts',diffs),('raw',raw),('cost',costs)]:
        save(OUT/f'budget269_{split}_{tag}_{what}.csv',values)
if __name__=='__main__':run(sys.argv[3:],sys.argv[1],sys.argv[2])
