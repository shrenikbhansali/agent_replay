"""410. Match every commitment first. Eligible only after sealed policy replay and hash checks."""
from follow410 import setup,folder,public,stage,perform,teach,approval,ROOT,sha,read,write,sys
from queryoracle import lookup,checks
from querystats import csvfile,dump
from loopstats import evidence
import numpy as np,collections
def audit(s,k):
    a,source,z,p=setup(s,k);d=folder(s,k);c=read(d/'complete.json')
    assert c['inputs']==p and len(c['steps'])==3
    w=public();book={};old=None;receipt=[]
    for t,e in enumerate(c['steps'],1):
        x=d/str(t);f,r=stage(source,t,z)
        assert e['model']==sha(x/'learned.json')and e['policy']==sha(x/'public.json')and e['executions']==sha(x/'signatures.json')
        train=read(f/'public.json');log=read(f/'history.json')
        assert log['W']==log['M']
        actions={j['uid']:j for j in log['events']}
        assert [j['uid']for j in log['events']if j['grade']]==[u for u,q in log['W']]
        for u,q in log['W']:
            k2=actions[u]['send'];assert actions[u]['grade']==1
            assert u not in book and train['policy'][u]['inc']==k2
            book[u]=approval(u,train['panel'][u],k2);assert book[u]['approved'][0]==q
        model=read(x/'learned.json')
        assert teach(w,book)==model
        dev=read(f/'deployment.json')
        out,obs,F=perform(w,w['dev'],dev['panel'],dev['policy'],model,old)
        assert out==read(x/'public.json')and F==read(x/'signatures.json')
        if t==1:old=model
        print('checked',s,k,t,len(book),flush=True)
        receipt.append(dict(counts=model['counts'],commit=out,fp=F,base=dev['policy'],time=e['total'],train=e['training']))
    return w,receipt
def effects(w,r,truth,past,t):
    U=w['dev'];idx=np.arange(len(U))
    y=np.array([[int(truth[u]is not None and q is not None and q[truth[u][0]]==truth[u][1])for q in r['fp'][u]]for u in U])
    K=y[:,:3].max(1)
    J=np.array([r['base'][u]['inc']for u in U])
    B=y[idx,np.maximum(0,J)]
    assert not any(B[J<0])
    assert np.array_equal(K,past['coverage'][t])and np.array_equal(B,past['chosen'][t])
    data=dict(base=B,coverage=K)
    out=r['commit'];pol=out['actions']
    if t==1:
        for label in ('frozen','newscore','newedits'):pol[label]=pol['current']
    for label,q in pol.items():
        assert all(v['inc']==j for v,j in zip(q,J))
        send=np.array([v['send']for v in q])
        g=(send>=3)
        A=y[idx,np.maximum(0,send)]
        access=np.array([int(not K[i]and bool(y[i,z['edits']].any()))for i,z in enumerate(q)])
        cost=np.array([len(v['edits'])for v in q])
        fixes=A*(1-B);harm=B*(1-A)
        assert np.all(fixes<=access)and np.all(fixes==A*g)and not any(A[send<0])
        kinds=[]
        for i,u in enumerate(U):
            if not g[i]:kinds.append('');continue
            op='first'if send[i]>=7 else'now'
            kinds.append(out['order'][op][u][q[i]['rank']]['kind'])
        special=np.array([int({'expressions','order'}<=set(s.split('+')))for s in kinds])
        fx=dict(chosen=A,gain=A-B,fix=fixes,harm=harm,changed=g.astype(int),access=access,extra=cost,
                joint_order_net=(A-B)*special,other_net=(A-B)*(1-special))
        print('after',t,label,*[int(v.sum())for v in fx.values()],flush=True)
        data.update({label+'_'+f:v for f,v in fx.items()})
    for g in pol:
        for f in ('chosen','access','extra'):data['current-'+g+'_'+f]=data['current_'+f]-data[g+'_'+f]
    data['interaction']=data['current_chosen']+data['frozen_chosen']-data['newscore_chosen']-data['newedits_chosen']
    return data
def run(s,k):
    d=folder(s,k)
    assert not (d/'checked.json').exists()
    w,rec=audit(s,k)
    hist=evidence(s,'all',int(k));truth,_=lookup(s,4)
    db=np.array([w['work'][u]['db']for u in w['dev']])
    rows=[];out=[]
    for t,r in enumerate(rec,1):
        data=effects(w,r,truth,hist.p,t)
        rows.append(dict(s=s,k=k,step=t,**r['counts'],train=r['train'],time=r['time'],**{g:int(v.sum())for g,v in data.items()}))
        for i,u in enumerate(w['dev']):
            out.append(dict(step=t,uid=u,db=db[i],**{g:int(v[i])for g,v in data.items()}))
    csvfile(d/'cases.csv',out);csvfile(d/'stages.csv',rows)
    print('frozen',s,k,write(d/'checked.json',dict(source=sha(d/'complete.json'),prior=hist.h,
        grader=sha(ROOT/'src'/'judge410.py'),private=checks(s,4),files={p.name:sha(p)for p in d.glob('*.csv')})))
if __name__=='__main__':run(*sys.argv[1:])

