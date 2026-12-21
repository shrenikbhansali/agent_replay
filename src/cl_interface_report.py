"""Check fixed-interface identification against all orders and wider outputs."""
from cl_interface import *
from cl_alias_eval import BOOK3,INDEX3,score,softmax,tie,center
from cl_alias_report import read as oldread
from cl_signatures import bound,report
from cl_delta_report import save,grouped,DEST
import argparse,csv

@lru_cache(None)
def refs():
    return {(int(x['seed']),x['part'],x['kind']):x for x in csv.DictReader(open(CHECK))}
def audit(m,s,h,k='other',size='all',readparent=True):
    path=location(m,s,h,k,size)
    d=load(path/'complete.json')
    assert (m,s,h,k,size)==tuple(d[u]for u in ('model','seed','history','stage','size'))
    assert sha(CHECK)==d['proof']
    par=origin(m,s,h,k)
    assert par.name==d['parent']and sha(par/'complete.json')==d['parenthash']
    assert d['adapter']==sha(par/'adapter/adapter_model.safetensors')
    assert all(sha(path/'code'/q)==v for q,v in load(path/'hashes.json').items())
    assert d['obs']==sha(path/'obs.npz')
    with np.load(path/'obs.npz',allow_pickle=False)as data:D=dict(data)
    assert all(np.isfinite(v).all()for v in D.values())
    assert d['counts']['steps']==d['counts']['train']==0 and d['gap']<.2
    seen=0;tokens=0;paths=set()
    for part in VIEWS:
        n=1 if part=='dev'else {'all':24,'one':1,'dev':0}[size]
        lo=['ask','empty',*map(str,range(n))]
        for sub in lo:
            key=part+'_'+sub
            paths.add(key);a=d['eval'][key]
            row=refs()[s,part,sub]
            assert a['fp']==row['fp']and a['rows']==int(row['count'])
            assert D[key].shape==(a['rows'],3)
            tokens+=a['tokens'];seen+=a['rows']
            if sub in ('empty','ask'):assert a['rows']==len(public(s,part))*(1 if sub=='empty'else 2)
            else:assert a['rows']==H*V
            if sub=='empty':assert D[key+'_hidden'].shape[0]==H
            if sub=='ask':assert D[key+'_alphabet'].shape==(H*2,8)
            if sub in ('ask','0'):
                z=D[key+'_top']
                assert z.shape==(a['rows'],)and z.min()>=0 and z.max()<d['vocabulary']
    assert paths==set(d['eval'])
    assert 0<d['counts']['eval']-tokens<24000
    old=oldread(m,s,h,k)[0] if readparent else None
    gap=delta=-1
    if 'test_0'in D and old is not None:
        delta0=np.abs(D['test_0']-old['B_active'].reshape(-1,3))
        gap=float(delta0.max())
        delta=int((D['test_0'].argmax(1)!=old['B_active'].reshape(-1,3).argmax(1)).sum())
    assert list(d['aliases'])==list(IDS[8:])and len(set(d['aliases'].values()))==8
    cost=dict(model=m,seed=s,h=h,stage=k,size=size,path=path.name,seconds=d['seconds'],rows=seen,tokens=tokens,
        max_reload=gap,changed=delta,peak=d['peak_mib'],**d['counts'])
    return D,d,cost,old
def question(public_rows,D,d,part):
    section=part+'_ask'
    ix=np.array([list(map(IDS.index,t['order']))for t in public_rows])-8
    logits=np.take_along_axis(D[section+'_alphabet'].reshape(H,2,8),ix[:,None,:],axis=2)
    arg=D[section+'_top'].reshape(H,2)
    options=np.array([[d['aliases'][c]for c in t['order']]for t in public_rows])
    free=arg[:,:,None]==options[:,None,:]
    assert free.sum(2).max()<=1
    return logits,free,arg
def compute(q,D,d,original):
    levels=original[:,INDEX3].astype(float)
    scores=score(original)
    ranks=np.argsort(-levels,axis=-1,kind='stable')
    ranked=np.eye(3)[ranks[:,:,0]]-np.eye(3)[ranks[:,:,2]]
    scores['rank3']=tie(estimate('code3',ranked))
    for j in (0,1,2,3,4,5,6):
        for key,base in [('p',softmax(levels)),('z',center(levels))]:
            scores[key+str(j)]=tie(estimate('code3',np.round(base,j)))
    ask,free,direct=question(q,D,d,'test')
    for j in range(2):
        scores['ask'+str(j)]=ask[:,j]
    scores['askavg']=ask.mean(1)
    # All methods below use canonical entry indices. Free-form invalid words count as incorrect.
    picks={k:which(q)[np.arange(H),a.argmax(1)]for k,a in scores.items()}
    for j in range(2):
        picks['free'+str(j)]=np.where(free[:,j].any(1),which(q)[np.arange(H),free[:,j].argmax(1)],-1)
    vote=[];corr=[];code=[];preds=[]
    for j in range(24):
        z=D['test_'+str(j)].reshape(H,V,3).astype(np.float64)
        out=z.argmax(-1)
        preds.append(out)
        vote.append(restore_order((out[:,:,None]==TABLE).sum(1),q,j))
        corr.append(restore_order(np.einsum('bfc,fjc->bj',center(z),np.eye(3)[TABLE]),q,j))
        code.append(restore_order(estimate('code3',z[:,INDEX3]),q,j))
    scores3=restore_order(scores['inv3'],q)
    hard=np.hstack(preds)
    for key,blocks in [('votes',vote),('alignment',corr),('inverse',code)]:
        for j in (2,4,8,12,24):picks[key+str(j)]=tie(np.sum(blocks[:j],axis=0)).argmax(1)
    top=D['test_0_top'].reshape(H,V)
    rawvalid=np.isin(top,d['actions'])
    rawchoices=(top[:,:,None]==np.array(d['actions']))
    picks['topvote']=which(q)[np.arange(H),np.einsum('bfc,fjc->bj',rawchoices.astype(int),np.eye(3,dtype=int)[TABLE]).argmax(1)]
    sig={'ranks3':ranks[:,:,:2].reshape(H,-1),'top81':top,'hard81':original.argmax(2),
         'ask2':ask.argmax(2),'free2':direct,'hard1944':hard,'repeat81':preds[0],
         'hard_plus_asks':np.hstack([hard,ask.argmax(2),direct,top]),
         'hard1944_plus81':np.hstack([hard,original.argmax(2)])}
    for j in (2,4,8,12):sig['orders'+str(j)]=hard[:,:j*V]
    return picks,scores3,sig,rawvalid.mean(1)
def stacks(records):
    assert all(set(t)==set(records[0])for t in records)
    return {k:np.stack([d[k]for d in records])for k in records[0]}
def check(m,s):
    costs=[];p=[];z=[];acts=[];valid=[];keys=[];est=[];earned=[];stale=[];constant=[]
    q=public(s,'test')
    for h in HIST:
        D,d,cost,old=audit(m,s,h)
        warm=oldread(m,s,h,'warm')[0]
        costs.append(cost)
        item,score3,sigs,raw=compute(q,D,d,old['B_active'])
        del D
        p.append(item);acts.append(sigs);z.append(score3);valid.append(raw)
        key=truth(s,h,'test')
        assert np.all(which(q)[np.arange(H),expected(s,h,'B','other')[0]]==key)
        keys.append(key)
        col,y=expected(s,h,'B','other')
        got=(warm['B_active'].argmax(2)==TABLE.T[col]).all(1)
        stale.append((sigs['hard81']==y[:,None]).all(1))
        constant.append((sigs['hard1944']==y[:,None]).all(1))
        earned.append(got)
        print('verified',m,s,h,cost['changed'],cost['max_reload'],flush=True)
    picks=stacks(p);sig=stacks(acts);keys=np.stack(keys);z=np.stack(z)
    valid=np.stack(valid);prior=np.array(earned).all(0)
    first=np.array(stale).all(0);entire=np.array(constant).all(0)
    both=first&entire
    masks=dict(all=np.ones(H,bool),initial=prior,stale81=first,initial_stale81=first&prior,stale1944=entire,
               initial_stale1944=prior&entire,both=both,initial_both=both&prior)
    perf=[];caps=[];rows=[];validity=[]
    for h in HIST:
        for i,t in enumerate(q):
            rows.append(dict(model=m,seed=s,h=h,j=t['j'],g=t['g'],entry=keys[h,i],
                      **{k:int(v[i])for k,v in masks.items()},**{k:int(v[h,i])for k,v in picks.items()}))
    for label,mask in masks.items():
        base=dict(model=m,seed=s,subset=label,requests=int(mask.sum()))
        if not mask.any():continue
        validity.append(dict(**base,top_abc=valid[:,mask].mean(),ask0_valid=(picks['free0'][:,mask]>=0).mean(),
                 ask1_valid=(picks['free1'][:,mask]>=0).mean()))
        for k,t in picks.items():
            v=t[:,mask]==keys[:,mask]
            perf.append(dict(**base,method=k,accuracy=v.mean(),count=v.sum(),all_four=v.all(0).sum()))
        for k,t in sig.items():
            r=report(bound(t[:,mask],keys[:,mask],z[:,mask]))
            if k=='hard1944'and label in ('stale1944','initial_stale1944','both','initial_both'):assert r['upper']==.25
            caps.append(dict(**base,exposure=k,**r))
            if k=='hard1944':
                print(label,base['requests'],round(r['upper'],4),round(r['accuracy'],4),flush=True)
    return costs,perf,caps,rows,validity
def main(m,seeds,suf):
    dest=DEST/('interfaces_'+m+suf)
    out=[check(m,s)for s in seeds]
    for typ,items in zip(['cost','rates','bound','detail','validity'],zip(*out)):
        flat=[t for v in items for t in v]
        save(dest/(typ+'.csv'),flat)
        if typ not in ('rates','bound','validity'):continue
        cols=['model','subset']+({'rates':['method'],'bound':['exposure']}.get(typ,[]))
        fields=[k for k in flat[0] if k not in cols+['seed']]
        avg=list(grouped(flat,cols,fields,True))
        save(dest/(typ+'_mean.csv'),avg)
        pool=[]
        for x in avg:
            sub=[v for v in flat if all(v[k]==x[k]for k in cols)]
            n=sum(t['requests']for t in sub)
            z={k:x[k]for k in cols}
            z.update(requests=n,runs=len(sub))
            for k in fields:
                if k=='requests':continue
                z[k]=sum(t[k]for t in sub)if k in ('count','all_four')else sum(t[k]*t['requests'] for t in sub)/n
            pool.append(z)
        save(dest/(typ+'_pooled.csv'),pool)
    print('Audited',sum(len(q[0])for q in out),'readers',sum(v['rows']for q in out for v in q[0]),'requests including repeats.')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('model',default='olmo1',nargs='?')
    a.add_argument('--pilot',action='store_true')
    args=a.parse_args()
    main(args.model,[11]if args.pilot else SEEDS,'_pilot'if args.pilot else '')
