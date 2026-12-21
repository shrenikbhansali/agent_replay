"""Study 275. Grading of the four common memory programs on old-development and untouched singletons."""
import sys,numpy as np
from api_data import ROOT,OUT,fn,dump,sha,read,accepted,write
from fixed_bank import WRITERS,requests,archive,inputs,old,actions,consistency
from api_bank import completed,load_calls,verify
from api_parity import triple,cells,audit
from api_report import paired,save
from api_factor import sensitivity
from collections import Counter
from itertools import product
def predictions(model,method):
    folder=completed(f'fixed275_{model}_{method}')
    verify(folder,['fixed_emit.py','lmcore.py','api_transfer.py','api_collect.py','fixed_bank.py','api_data.py','api_bank.py',
        'api_lessons.py','api_prompts.py','api_plan.py','solver_collect.py','solver_student.py'])
    info,rows=load_calls(folder)
    path,seq=old(model,method)
    assert info['adapter']==sha(path/'adapter_model.safetensors')
    assert info['model']==model and info['method']==method and info['inputs']==inputs(model)
    bank=archive(model)
    assert info['archive']==bank
    expected={(u,m)for m,batch in requests(model)for u,_ in batch}
    props={(r['uid'],r['policy']):r for r in rows}
    assert len(rows)==len(expected)and set(props)==expected
    assert all(r['eos']or len(r['ids'])==128 for r in rows)
    return bank,props
def arms(model,method):
    bank,props=predictions(model,method)
    sx,sy=read(fn('single','tasks')),read(fn('single','y'))
    dy=read(fn('dev','y'))
    tx,ty=read(fn('train','tasks')),read(fn('train','y'))
    seen=set(k['name']for k in tx.values())
    prior=set(dump([k['name'],ty[u]])for u,k in tx.items())
    data={'dev':[],'single':[]}
    for u,q,names in actions():
        name='single'if len(names)==1 else'dev'
        y={sx[u]['name']:sy[u]}if name=='single'else{z['name']:z['arguments']for z in dy[u]['answer']}
        group='|'.join(sorted(y))
        hold=sum(k not in seen for k in y)
        rpt=sum(dump([k,v])in prior for k,v in y.items())
        match=sum(any(dump(ty[i])==dump(v)for i in bank.get(k,[])) for k,v in y.items())
        supported=sum(k in bank for k in y)
        calls=[]
        for j,k in enumerate(names):
            obs=[]
            for state in range(4):
                use=state if k in bank else state%2
                r=props[(f'{u}-{j}',str(use))]
                score=int(k in y and accepted(r['response'],y[k]))
                obs.append([score,r['inp'],len(r['ids'])])
            assert obs[0][1]+obs[3][1]==obs[1][1]+obs[2][1]
            calls.append(obs)
        data[name].append((u,group,hold,rpt,match,supported,calls))
    assert len(data['single'])==1613 and len(data['dev'])==538
    return data
def singles(a,b):
    x=a[:,0];y=b[:,0]
    low=(x[:,1]+x[:,2])/2
    high=(y[:,0]+y[:,3])/2
    p=(low+high)/2
    c=(x[:,0]+x[:,3])/2
    e=(y[:,1]+y[:,2])/2
    q=(c+e)/2
    z=dict(plus=p[:,0],minus=q[:,0],diff=p[:,0]-q[:,0],neutral=(p[:,0]+q[:,0])/2,
        split=(low[:,0]+e[:,0])/2,stack=(c[:,0]+high[:,0])/2,
        plus_vs_split=(high[:,0]-e[:,0])/2,before_stack=c[:,0],before_split=low[:,0],
        after_stack=high[:,0],after_split=e[:,0],before_effect=c[:,0]-low[:,0],after_effect=high[:,0]-e[:,0],
        input_plus=p[:,1],input_gap=p[:,1]-q[:,1],output_plus=p[:,2],output_gap=p[:,2]-q[:,2])
    for k,r in (('a',x),('b',y)):
        for j,key in enumerate(('bare','page','examples','both')):z[k+'_'+key]=r[:,j,0]
        z[k+'_substitutes']=(r[:,1,0]+r[:,2,0]-r[:,0,0]-r[:,3,0])
    assert np.allclose(z['diff'],(z['a_substitutes']-z['b_substitutes'])/4)
    return z
def summarize(label,ds,runname,writers):
    stats=[];raw=[]
    for typ in ('single','dev'):
        vals={};info=None
        for k,r in ds.items():
            v=[v[:-1]for v in r[typ]]
            if info is None:info=v
            assert info==v
            vals[k]=np.array([q[-1]for q in r[typ]],float)
        uid,grp,held,reuse,match,known=map(np.asarray,zip(*info))
        masks=dict(all=held>=0,seen=held==0,held=held>0,fresh=reuse==0,seenfresh=(held==0)&(reuse==0),
                   nocopy=match==0,stored=known==vals[writers[0]].shape[1],storedfresh=(known==vals[writers[0]].shape[1])&(reuse==0))
        for b,a in [('mix','page'),('pair','pairpage'),('pair','page'),('pair','mix'),('pairpage','page')]:
            if b not in vals or a not in vals:continue
            obs=(singles if typ=='single' else triple)(vals[a],vals[b])
            assert np.max(np.abs(obs['input_gap']))==0
            assert np.allclose(obs['plus']+obs['minus'],obs['stack']+obs['split'])
            print(label,typ,b,a,*[round(obs[k].mean(),5)for k in ('diff','plus','minus','split','before_effect','after_effect')],flush=True)
            for i,u in enumerate(uid):
                row=dict(model=label,task=typ,b=b,a=a,uid=u,group=grp[i],held=held[i],reused=reuse[i],
                         copy=match[i],supported=known[i])
                raw.append(dict(**row,**{k:arr[i]for k,arr in obs.items()}))
            for typ2,mask in masks.items():
                n=mask.sum()
                if not n:continue
                v=np.stack(list(obs.values()),1)[mask];g=grp[mask]
                u=v.mean(0)
                l,h=paired(v,g,4000)
                sl,sh=sensitivity(v,g)
                unique,ix=np.unique(g,return_inverse=True)
                groupavg=np.mean(np.stack([v[ix==i].mean(0)for i in range(len(unique))]),0)
                for i,k in enumerate(obs):
                    stats.append(dict(model=label,task=typ,b=b,a=a,subset=typ2,n=n,groups=len(unique),metric=k,
                          mean=u[i],lo=l[i],hi=h[i],slo=sl[i],shi=sh[i],macro=groupavg[i]))
    pref=OUT/f'fixed275_{label}_{runname}'
    save(OUT/f'{pref.name}_summary.csv',stats)
    allcols=list(dict.fromkeys(k for r in raw for k in r))
    save(OUT/f'{pref.name}_records.csv',[{k:r.get(k,'')for k in allcols}for r in raw])
    np.savez_compressed(OUT/f'{pref.name}_cells.npz',**{k+'_'+t:np.array([r[-1]for r in v[t]])for k,v in ds.items()for t in v})
def main(label,runname,writers):
    audit();consistency(label)
    ds={w:arms(label,w)for w in writers}
    for t in ('dev','single'):
        q=np.stack([np.array([r[-1]for r in vv[t]])[:,:,:,1]for vv in ds.values()])
        assert np.all(q==q[0])
    summarize(label,ds,runname,writers)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2],sys.argv[3:]or WRITERS)
