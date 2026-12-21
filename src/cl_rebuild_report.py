"""Rebuild one program per service on disjoint utterances and execute in a separate runtime."""
from cl_interface_report import audit,question
from cl_interface import *
from cl_alias_eval import score,INDEX3,CALLS,BOOK3,center,estimate,tie
from cl_delta_report import save,grouped,DEST
from cl_rebuild import normalized,fit,choose,prior,export,Policy,task_classifier,play,CANDIDATE
from cl_alias_report import read as oldread
from pathlib import Path
import argparse,math,csv
NS=(1,2,4,8,16,32)
ADAPT=('inv3','hard3','vote3','vote81','one_at_a_time','corr3','prob3','fit81','ask0','unit3','uniform','recorded')
PAIR={'inv3','hard3','vote81','one_at_a_time','fit81','recorded','ask0','corr3','prob3'}
CHARGES={**CALLS,'unit3':3,'uniform':0,'recorded':0,'ask0':1,'ask1':1,'askvote':2,'top81':81,'ranks3':3}
def tasks(s,g):
    t=tuple(sorted({x['intent']for x in people(s,'dev')if x['g']==g}))
    assert len(t)==4
    return t
def items(s,part,g):
    rows=public(s,part)
    tab={v['j']:v['intent']for v in people(s,part)}
    idx=np.array([i for i,t in enumerate(rows)if t['g']==g])
    assert len(idx)==128
    q=[rows[i]for i in idx];label=np.array([tab[r['j']]for r in q])
    assert set(Counter(label).values())=={32}
    return idx,q,label
def evidence(D,d,q):
    # The 81 observations are a single common cache. Each rule receives its prespecified columns.
    z=D['dev_0'].reshape(H,V,3)
    picks=score(z)
    picks['unit3']=normalized(picks['inv3'])
    ask,free,last=question(q,D,d,'dev')
    picks.update(ask0=ask[:,0],ask1=ask[:,1],askvote=np.eye(4)[ask.argmax(-1)].sum(1))
    top=D['dev_0_top'].reshape(H,V)
    picks['top81']=np.einsum('bfc,fjc->bj',(top[:,:,None]==np.array(d['actions'])).astype(int),np.eye(3,dtype=int)[TABLE])
    ranks=np.argsort(-z[:,INDEX3],axis=-1,kind='stable')
    picks['ranks3']=tie(estimate('code3',np.eye(3)[ranks[:,:,0]]-np.eye(3)[ranks[:,:,2]]))
    picks={k:restore_order(a,q)for k,a in picks.items()if k!='naive'}
    picks['uniform']=np.zeros((H,4))
    assert set(picks)==set(CHARGES)-{'recorded','naive'}
    sig=dict(hard3=z[:,INDEX3].argmax(2),hard81=z.argmax(2),ask=ask.argmax(-1),ranks3=ranks[:,:,:2].reshape(H,-1),top81=top)
    return picks,sig
def proposal(s,g,tasks0,labels,action,default):
    results=[]
    for rep in range(32):
        rng=roll('rebuild live stream',s,g,rep)
        ids=list(range(128));rng.shuffle(ids)
        req=np.array([tasks0.index(labels[i])for i in ids])
        menu=np.array([[rng.randrange(3)for _ in range(4)]for i in ids])
        results.append((req,menu))
    return results
def checkrun(s,g,tasks0,key,labels,manifest,defaults,correct,heldout):
    # Execute the serialized program. Use a canonical row order as each valid mapping occurs once.
    agents=Policy(manifest)
    assert agents.service==g and sorted(agents.entries)==list(tasks0)
    menu=[dict(zip(names(g),x))for x in TABLE]
    for i,(topic,choice)in enumerate(zip(labels,correct)):
        default=int(defaults[i])
        for board,view in [({},'live'),(dict(heldout[i]['other']),'live'),(dict(heldout[i]['presented']),'review')]:
            assert agents.act(g,topic,view,board,default)==default
        raw=[agents.act(g,topic,'live',x,default)for x in menu]
        assert np.array_equal(raw,TABLE[:,choice])
def hard_limits(s,signatures):
    # Oracle is given the public grouping and a local answer key at evaluation only.
    out=[]
    for k in signatures[0]:
        x=np.stack([r[k]for r in signatures])
        for n in NS:
            service=[];topics=[];bag=[]
            for g in (2,3):
                idx,rows,l=items(s,'dev',g)
                per=[]
                for t in tasks(s,g):
                    j=idx[l==t][:n]
                    z=x[:,j].reshape(4,-1)
                    per.append(z)
                    topics.append(len(np.unique(z,axis=0))/4)
                merged=np.hstack(per)
                bag.append(merged)
                service.append(len(np.unique(merged,axis=0))/4)
            out.append(dict(seed=s,exposure=k,n=n,task_bound=np.mean(topics),service_bound=np.mean(service),
                    all_bound=len(np.unique(np.hstack(bag),axis=0))/4))
    return out
def per_service(m,s,h,g,scores,D,old,stage,trace_all=False):
    T=tasks(s,g)
    dev,q,labels=items(s,'dev',g);test,held,answer=items(s,'test',g)
    trainids={x['j']for x in q};assert trainids.isdisjoint(x['j']for x in held)
    assert len(trainids)==128
    F=old['B_fallback'][test]
    route=F[:,0].argmax(1)
    reference={r['j']:r for r in group(s,'B')}
    heldout=[reference[t['j']]for t in held]
    usual=np.array([t['now'if stage=='other'else'prior']for t in heldout])
    ordinary=route==usual
    truth0=truth(s,h,'test')[test]
    true=np.array([truth0[np.flatnonzero(answer==t)[0]]for t in T])
    assert set(true)==set(range(4))
    assert all(true[T.index(a)]==b for a,b in zip(answer,truth0))
    trueid,=np.flatnonzero((CANDIDATE==true).all(1))
    streams=proposal(s,g,T,answer,route,usual)
    static=[];feedback=[];manifests=[];traces=[];detail=[]
    for n in NS:
        sel=np.concatenate([np.flatnonzero(labels==k)[:n]for k in T])
        assert len(set(sel.tolist()))==4*n
        preds=task_classifier([q[i]['en']for i in sel],labels[sel],D['dev_empty_hidden'][dev[sel]],
                            [t['en']for t in held],D['test_empty_hidden'][test])
        preds.update(known=answer)
        forecasts={p:np.array([T.index(t)for t in outputs])for p,outputs in preds.items()}
        mats={name:fit(labels,T,obs[dev],n)for name,obs in scores.items()}
        mats['recorded']=np.eye(4)[true]
        for name,mat in mats.items():
            base=dict(model=m,seed=s,h=h,group=g,n=n,method=name)
            calls=CHARGES[name]*4*n
            for rule in (['permutation','independent'] if name in PAIR else ['permutation']):
                key=choose(mat,rule=='permutation')
                manifest=export(g,T,names(g),key)
                manifests.append(dict(**base,rule=rule,json=manifest,bytes=len(manifest.encode()),probes=calls))
                valid=Policy(manifest)
                assert all(valid.entries[t]==names(g)[key[j]]for j,t in enumerate(T))
                for typ,values in forecasts.items():
                    col=key[values]
                    ok=col==truth0
                    same=preds[typ]==answer
                    if typ=='known':assert np.isclose(ok.mean(),(key==true).mean())
                    if name=='recorded':assert np.array_equal(ok,same)
                    if n==32 and rule=='permutation' and name in ('inv3','vote81','hard3','recorded','one_at_a_time'):
                        checkrun(s,g,T,key,preds[typ],manifest,route,col,heldout)
                        for j,t in enumerate(held):
                            detail.append(dict(**base,rule=rule,access=typ,id=t['j'],topic=answer[j],
                                predicted=preds[typ][j],target=truth0[j],key=col[j],ordinary=int(ordinary[j]),all81=int(ok[j])))
                    static.append(dict(**base,rule=rule,access=typ,calls=calls,bytes=len(manifest.encode()),
                        task=same.mean(),key=(key==true).mean(),service=int((key==true).all()),
                        whole=ok.mean(),joint=(ok&ordinary).mean(),ordinary=ordinary.mean(),
                        action=(1+2*ok.mean())/3,any=int(ok.all())))
            if n!=32 or name not in ADAPT:continue
            weight=prior(mat)if name!='recorded'else np.eye(24)[trueid]
            if name=='uniform':assert np.allclose(weight,1/24)
            for rep,(task,board)in enumerate(streams):
                do_trace=trace_all or (rep==0 and name in ('inv3','uniform','vote81'))
                stats,log=play(task,board,true,weight,trace=do_trace)
                feedback.append(dict(**base,rep=rep,**stats))
                for e in log:
                    traces.append(dict(**base,rep=rep,**e))
    print('programs',s,h,g,len(manifests),'adaptive',len(feedback),flush=True)
    return dict(static=static,feedback=feedback,manifest=manifests,trace=traces,detail=detail)
def collect(m,seeds,stage,size,suffix):
    dest=DEST/('rebuild_'+m+'_'+stage+suffix)
    data=defaultdict(list)
    for s in seeds:
        signatures=[]
        for h in HIST:
            D,d,cost,old=audit(m,s,h,stage,size)
            data['cost'].append(cost)
            q=public(s,'dev')
            scores,sig=evidence(D,d,q)
            signatures.append(sig)
            for g in (2,3):
                batch=per_service(m,s,h,g,scores,D,old,stage)
                for name,values in batch.items():data[name].extend(values)
        data['hard'].extend(hard_limits(s,signatures))
    for typ,rows in data.items():
        save(dest/(typ+'.csv'),rows)
        if typ not in ('static','feedback','hard'):continue
        cols={'static':['n','method','rule','access'],'feedback':['n','method'],'hard':['n','exposure']}[typ]
        fields=[v for v in rows[0]if v not in cols+['seed','model','h','group','rep']]
        per=list(grouped(rows,cols+['seed'],fields))
        if typ=='static':
            agents=list(grouped(rows,cols+['seed','h'],fields))
            save(dest/'agent.csv',agents)
            for a in agents:a['exact']=int(a['service']==1)
            per=list(grouped(agents,cols+['seed'],fields+['exact']))
            fields=fields+['exact']
        avg=list(grouped(per,cols,fields,True))
        save(dest/(typ+'_split.csv'),per);save(dest/(typ+'_mean.csv'),avg)
        if typ=='static':
            for a in avg:
                if a['n']==32 and a['access']in ('known','state','words')and a['rule']=='permutation'and a['method']in ADAPT:
                    print(a['method'],a['access'],*[round(100*a[v],2)for v in ('task','service','exact','whole','joint')])
        if typ=='feedback':
            for a in avg:print('mistakes',a['method'],*[round(a[v],3)for v in ('mistakes','static_errors','turns','identified')])
    print('Checked',len(data['cost']),'readers',len(data['manifest']),'programs',len(data['feedback']),'streams.',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('model',default='olmo1',nargs='?')
    a.add_argument('--stage',default='other',choices=('warm','other'))
    a.add_argument('--size',default='all',choices=('all','one','dev'))
    a.add_argument('--pilot',action='store_true')
    v=a.parse_args()
    collect(v.model,[11]if v.pilot else SEEDS,v.stage,v.size,'_pilot'if v.pilot else '')
