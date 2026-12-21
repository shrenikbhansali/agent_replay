"""321. Offline causal diagnostics, paired by product family. Inputs come only from locked and replayed actions."""
from inspect_issue import variants,policy,ARMS,stem,constant,tag,cases,OUT,ROOT,read,sha
from shop_world import HOME
from shop_eval import cases_path
from inspect_audit import locate
from shop_summary import boot
from factor307 import read as csvread,write as table
from shop_pool import lists
from collections import defaultdict
import time,sys,numpy as np
def reports(job):
    z=read(cases('check321_'+job,'done'))
    assert z['validator']==sha(ROOT/'src'/'inspect_validate.py')
    assert z['grader']==sha(ROOT/'src'/'inspect_replay.py')
    for k,v in z['reports'].items():assert v==sha(cases(k,'audit'))
    return z['reports']
def data(k):
    a=read(cases(k,'audit'))
    assert a['key']==k and sha(cases_path(k))==a['sha']
    assert a['grader']==sha(ROOT/'src'/'inspect_replay.py')
    p=cases(k,'seal')
    assert a['trace']==sha(p)
    f=read(p)
    assert sha(cases(k,'actions'))==f['actions']
    assert f['split']=='dev'
    z=csvread(cases_path(k));assert len(z)==len(set(v['uid']for v in z))==678
    return [(v['uid'],v['group'],v['item'])for v in z],{t:np.array([float(v[t])for v in z])for t in ['success','reward','actions','opens','inspected','target','seen']},f
def finalkeys(k):
    traces=read(cases(k,'actions'))
    return {u:[z[1]for z in t if z[0]=='open'][-1]for u,t in traces.items()}
def references():
    checked=reports('baseline')
    assert set(checked)=={constant(t)for t in range(4)}
    rows=[];keys=[];ref=None
    for k in range(4):
        j,r,s=data(constant(k))
        if ref is None:ref=j
        assert ref==j
        rows.append(r);keys.append(finalkeys(constant(k)))
    order={u:[v[u]for v in keys]for u,g,r in ref}
    assert all(len(set(v))==4 for v in order.values())
    return ref,{k:np.stack([r[k]for r in rows],1)for k in ('success','reward')},order
def check(d,ref,obs,key):
    rid,row,sig=data(key);assert rid==ref
    chosen=finalkeys(key)
    out=np.array([obs[u].index(chosen[u])for u,g,i in ref])
    for k in ('success','reward'):
        assert np.array_equal(d[k][np.arange(len(ref)),out],row[k])
    return row,sig,out
def reader(job,ref,outcomes,obs):
    r=reports(job)
    d=locate(job);args=read(d/'args.json')
    z=read(cases(stem(job),'policy'))
    assert z['input']==job and set(z['issued'])==set(r)
    p=OUT/(stem(job)+'_policy.npz')
    assert sha(p)==z['npz']
    score=np.load(p,allow_pickle=False)
    vals={};perf={};keyed={}
    y=outcomes['success']
    for arm,l in variants():
        k=policy(job,arm,l)
        assert k in r
        row,sig,choice=check(outcomes,ref,obs,k)
        pred=score['pred_'+arm]
        prob=np.clip(pred,0.,1.)
        mask=score['mask_'+arm+'_'+l]
        row['probes']=mask.sum((1,2))*(0. if arm=='external'else 1.)
        assert int(row['probes'].sum())==sig['info']['model']
        row['slots']=choice+1
        assert np.array_equal(mask[:,1].sum(1),row['inspected'])
        if l=='four':
            assert np.array_equal(choice,np.argmax(pred[:,1],axis=1))
            for j in [0,1]:
                p=prob[:,j]
                z0=p[np.arange(len(y)),choice]
                perf[arm,j]=dict(brier=((p-y)**2).mean(1),bias=(p-y).mean(1),
                       top=y[np.arange(len(y)),np.argmax(pred[:,j],axis=1)],
                       chosenBrier=(z0-row['success'])**2,chosenBias=z0-row['success'])
        vals[arm,l]=row
        keyed[arm,l]=choice
    score.close()
    return args,vals,perf,keyed
def run(tag0,jobs):
    ref,obs,order=references()
    match=read(HOME/'families309.json')
    assert match['streams']==sha(lists())
    groups=[r[1]for r in ref];own=np.array([match['pool'][u]=='A'for u,_,_ in ref])
    assert own.sum()==354 and len(set(groups))==221
    nseen=sum(match['seen']['3000'].values())
    baselines={}
    for l,k in [('four',tag('all',4)),('two',tag('all',2)),('one',tag('base',1)),('stop',tag('early',4))]:
        b,_,ch=check(obs,ref,order,k);baselines[l]=dict(b,slots=ch+1.,probes=np.zeros(len(ch)))
    obj={};conf={};pr=[];swaps=[];ledgers=[]
    for job in jobs:
        args,ps,pc,keys=reader(job,ref,obs,order)
        conf[job]=args
        assert args['pool']not in obj
        obj[args['pool']]=(ps,pc,keys)
        dd=read(locate(job)/'done.json')
        def expense(prefix):return sum(z['prompts']for z in dd['charges']if z['reason'].startswith(prefix))
        ledgers.append(dict(reader=job,pool=args['pool'],size=args['size'],steps=dd['counts']['steps'],
             train=dd['counts']['train'],eval=dd['counts']['eval'],tokens=dd['counts']['train']+dd['counts']['eval'],
             incoming=expense('arrive'),diagnostic=expense('latest'),repeat=expense('again'),cal=expense('cal'),dev=expense('dev'),
             wall=dd['wall'],peak=dd['peak']))
    assert set(obj)==set('AB')
    assert len({tuple(sorted((k,v)for k,v in a.items()if k!='pool'))for a in conf.values()})==1
    def merge(a,b,m):
        assert a.shape==b.shape==own.shape
        if m=='A':return a
        if m=='B':return b
        return np.where(own if m=='own'else ~own,a,b)
    def results(src,subset,metric,parts):
        stats=boot(parts,groups)
        for t in stats:pr.append(dict(kind=src,subset=subset,available=nseen,metric=metric,**t))
    def differences(q,arms):
        for arm in arms:
            if arm!='transfer'and arm in q:q['vs_'+arm]=q['transfer']-q[arm]
    for mode in ['other','own','A','B']:
        for limit in ['four','two','stop']:
            keys=[k for k,l in variants()if l==limit]
            for metric in ['success','reward','actions','inspected','opens','target','probes']:
                vals={arm:merge(*[obj[k][0][arm,limit][metric]for k in 'AB'],mode)for arm in keys}
                vals['fixed']=baselines[limit][metric]
                vals['first']=baselines['one'][metric]
                if metric in obs:vals['oracle']=obs[metric].max(1)
                differences(vals,keys+['fixed','first'])
                results(limit,mode,metric,vals)
            t={arm:merge(*[obj[k][2][arm,limit]for k in 'AB'],mode)for arm in keys}
            results(limit,mode,'choice_disagreement',{k:(t['transfer']!=t[k]).astype(float)for k in t if k!='transfer'})
        for j in [0,1]:
            for metric in ['brier','bias','chosenBrier','chosenBias','top']:
                vals={arm:merge(*[obj[k][1][arm,j][metric]for k in 'AB'],mode)for arm in ARMS}
                differences(vals,ARMS)
                results(['title','detail'][j],mode,metric,vals)
    key='compare321_'+tag0
    table(OUT/(key+'_cost.csv'),ledgers)
    table(OUT/(key+'_tests.csv'),pr)
    for r in pr:
        if r['subset']=='other' and ((r['kind']in ['four','two','stop']and r['metric']=='success')or (r['kind']=='detail'and r['metric']=='brier')):
            if r['contrast']in ('transfer','arrival','latest','stack','heldstack','fixed','neural','external','vs_latest','vs_arrival','vs_fixed','vs_neural'):
                print(key,r['kind'],r['contrast'],*[round(r[k]*100,3)for k in ('mean','low','high')],r['better'],r['worse'],flush=True)
    print('verified',key,len(ref),len(pr),nseen,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
