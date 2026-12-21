"""357. Audit message construction, weight and rule replay, and compare held-out decisions."""
from pupil import paths,openbook,split,amounts,read,write,sha,ROOT,OUT
from discrete import MASS,BUDGETS,stem,scripts,budget,action,source,rands,norms
from practicecheck import make,archive,score,boot,table,AREACODES,references,boards,propose,torch,diff
from practice import replay
from structmodel import parameters
from exactcheck import spot,state
from structcheck import recover
from collections import Counter
import sys,os,numpy as np,time
def proof(m,a):
    src,d=paths(m,a)
    r=read(src.parent/'complete.json');recipient=read(d/'complete.json')
    assert r['key']==sha(src/'approved.json')==recipient['approved']
    assert r['lists']==sha(src/'lists.npz')==recipient['message']
    assert (m,a)==(r['m'],r['a'])
    assert recipient['code']==sha(ROOT/'src'/'pupil.py')
    assert recipient['scores']==sha(d/'scores.npz')
    saved=read(src.parent/'hashes.json')
    expected={q.name:sha(q)for q in scripts()+[ROOT/'src'/'lmcore.py']}
    assert saved==expected and all(sha(src.parent/'code'/k)==h for k,h in saved.items())
    return src,d,r,recipient
def changes(v,teacher):
    return {k:2*float((x*teacher[k]).sum())-float(x.square().sum())for k,x in v.items()}
def model(m,a,g):
    d=spot(m,a,'v1');b=g.b
    aa=read(d/'complete.json')
    return {k:b.primary+state(d,v,aa['cases'][v])['t']for k,v in [('B','full_111'),('P','full_000')]}
def activate(g,s,v):
    b=g.b
    t=parameters(g,v,b.n,s)
    x,e,h,p=recover(b,t,b.n,s)
    assert np.max(abs(h-b.primary))<1.e-8
    return x+e
def run(m,a):
    torch.set_num_threads(3);start=time.monotonic()
    src,d,r,c=proof(m,a)
    P,v0=source(m,a)
    assert r['source']==sha(P/'complete.json')
    g,s,T,e,z,sig=archive(m,a,'cpu');b=g.b
    assert c['base']==b.cert and read(src/'approved.json')==e and z.n==r['n']
    z1,items=openbook(m,a,b)
    for k in ('p','q','i'):assert np.array_equal(getattr(z,k),getattr(z1,k))
    plans=split(items,z)
    with np.load(P/'flows.npz')as f:flows=dict(f.items())
    with np.load(d/'scores.npz')as f:predictions=dict(f.items())
    assert set(plans)==set(predictions)==set(c['cells'])
    for n in BUDGETS:
        for k,row in rands(z,flows['B_wrm'],n).items():assert np.array_equal(row,items[str(n)+'_'+k])
    control=model(m,a,g);dev=b.u.limit[b.n]
    xs={};transfer={};metadata=[]
    for key,cell in c['cells'].items():
        recipe=plans[key]
        assert cell['columns']==recipe
        x=make(g,z,[amounts(items[k],z.n)for k in recipe])
        u=activate(g,s,x)
        assert np.max(abs(u[dev:]-predictions[key]))<1.e-6
        xs[key]=u
        assert sha(d/(key+'.json'))==cell['plan']
        for key0,k0 in [(k,k[-1])for k in set(recipe)]:
            n,k=key0.split('_',1)
            if key0 not in r['values']:continue
            if key.endswith('apart'):continue
            teacher,parts=action(k)
            delta=changes(x,T[teacher].v)
            check=sum(delta[j]for j in delta if j[0]in parts or(j[0]=='g'and'r'in parts))
            review=r['values'][key0]
            assert abs(check+review[-1])<1.e-5,(key,key0,check,review)
            assert len(review)==3 and np.all(np.diff(review)<=1.e-6)
        target=T['P'if 'P_common'in key else'B'].v
        errors=diff(x,target)**2
        metadata.append(dict(key=key,error=sum(errors),w=errors[0],r=errors[1],m=errors[2],
             **{t:cell[t]for t in ['bits','comparisons','requests','size']}))
        if key.endswith('common'):print('reconstructed',key,round(sum(errors),4),round(time.monotonic()-start,1),flush=True)
    for key in ['B_target','P_target','B_joint','B_separate','B_keyed']:
        plan=v0['states'][key]['recipe']
        if plan=='target':v=T[key[0]].v
        else:v=replay(g,s,z,{k:flows[key[0]+'_'+p]for k,p in zip('wrm',plan)})
        xs[key]=activate(g,s,v)
    for key,vec in xs.items():
        for which,h in [('prior',b.primary),('cal',control['P'])]:
            out=propose(b.u,vec,h,b.n,b.total)
            if which=='prior':
                if key in plans:assert out==read(d/(key+'.json'))
                else:assert out==read(P/(key+'.json'))
            transfer[which+'_'+key]=out
    transfer['teacher_B']=propose(b.u,xs['B_target'],control['B'],b.n,b.total)
    transfer['teacher_P']=transfer['cal_P_target']
    exact=spot(m,a,'v1')
    for case,arm in [('P','000'),('B','111')]:
        assert transfer['teacher_'+case]==read(exact/f'full_{arm}_plandev.json')
    area=AREACODES[a]
    ref=references(area,'dev',boards(area,'dev'))
    groups=np.array([v['group']for v in ref.values()])
    allv={};summary=[]
    for key,p in transfer.items():
        y,u,v=score(ref,p);allv[key]=y
        summary.append(dict(key=key,wins=y.sum(),exact=y.mean(),nodes=u.mean(),edges=v.mean()))
    diffx={}
    for k in ('prior','cal'):
        for n in BUDGETS:
            mark=f'{k}_{n}_';base=allv[mark+'B_common']
            for t in ['P_target','B_target','B_joint','B_separate','B_keyed']:
                diffx[mark+'vs_'+t]=base-allv[k+'_'+t]
            for t in ['P_common','B_wr','B_w','B_r','B_m','uniform','request','sampled','apart','short']:
                diffx[mark+'vs_'+t]=base-allv[mark+t]
            diffx[mark+'vs_teacher']=base-allv['teacher_B']
            diffx[mark+'P_vs_P']=allv[mark+'P_common']-allv[k+'_P_target']
    diffx['cal_continuous_vs_P']=allv['cal_B_joint']-allv['cal_P_target']
    diffx['cal_continuous_vs_teacher']=allv['cal_B_joint']-allv['teacher_B']
    results=boot({**allv,**diffx},groups)
    table(d/'messages.csv',metadata)
    table(d/'summary.csv',summary)
    table(d/'cases.csv',[dict(uid=u,group=groups[j],**{k:x[j]for k,x in allv.items()})for j,u in enumerate(ref)])
    table(d/'groups.csv',results)
    for row in results:
        k=row['contrast']
        if k in ('prior_1536_vs_P_target','prior_6144_vs_P_target','cal_1536_vs_P_target','cal_6144_vs_P_target','cal_continuous_vs_P','cal_6144_vs_P_common','cal_6144_vs_apart'):
            print('effect',m,a,k,*[round(row[q]*100,3)for q in ('mean','low','high')])
    print('graded',m,a,write(d/'verified.json',dict(score={p:sha(d/(p+'.csv'))for p in ('messages','summary','cases','groups')},
          inputs=sha(d/'complete.json'),code=sha(ROOT/'src'/'listgrade.py'))),round(time.monotonic()-start,1))
if __name__=='__main__':run(*sys.argv[1:])
