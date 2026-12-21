"""Weighted deployment experiments, with retrieval, historical bits and current-query confidence controls."""
import sqlite3,os,sys,itertools,collections
import confident871 as gate
import testing865 as readout
from testing865 import policy,stream,FITS,load,put,hx,sha,Path,ROOT,read,write,interval
import numpy as np
OUT=ROOT/'results/program/872'
def selectors(m,kind,draws):
    out={k:[]for k in gate.RULES};witness={};cost=[]
    for d in draws:
        h=kind+d;stack={k:[]for k in gate.RULES};f=[]
        for part in (['left','right']if m=='olmo13'else ['full']):
            bits,witness[h+part]=gate.access(m,h,part)
            ids=gate.block(m,h,part);f.extend(ids)
            job=load(gate.dest(m,h,part)/'checked.json')['job']
            z=load(gate.home(m,h,part,job)/'sealed.json')
            info=load(gate.prompts.loc(m))['info'][kind]
            cost.append(dict(model=m,kind=kind,draw=d,part=part,job=job,adapters=len(ids),
                        gpu_seconds=z['elapsed'],peak=z['peak'],queries=1169,**info['fee']))
            for k,x in bits.items():stack[k].append(x)
        assert f==list(range(7))
        for k in gate.RULES:out[k].append(np.concatenate(stack[k],axis=0))
    q={k:np.stack(v,axis=0).transpose(2,0,1)for k,v in out.items()}
    assert all(v.shape==(1169,len(draws),7)and np.all(abs(v)==1)for v in q.values())
    return q,witness,cost
def choose(arr,rules,lookup,blank,logged):
    minus,plus=arr[:,:,:6,0],arr[:,:,:6,1]
    bm=np.broadcast_to(arr[:,:,6:7,0],minus.shape)
    bp=np.broadcast_to(arr[:,:,6:7,1],plus.shape)
    switch=dict(archive=lookup,blank=blank,log=logged,positive=np.ones_like(lookup),negative=-np.ones_like(lookup))
    for k,v in rules.items():
        switch[k]=v[:,:,:6];switch['B.'+k]=np.broadcast_to(v[:,:,6:7],lookup.shape)
    assert all(x.shape==minus.shape[:-1]and np.all(abs(x)==1)for x in switch.values())
    selected={k:np.where(x[...,None]>0,bp if k.startswith('B.')else plus,bm if k.startswith('B.')else minus)for k,x in switch.items()}
    selected.update(coin=.5*(plus+minus),Bcoin=.5*(bp+bm),Bpos=bp,Bneg=bm)
    assert all(x.shape==plus.shape for x in selected.values())
    assert np.all(selected['positive']+selected['negative']==2*selected['coin'])
    return selected,switch
def evaluate(m):
    draws='123'if m=='olmo7'else'1'
    prior=readout.OUT/m;doc=load(prior/'checked.json')
    assert all(sha(prior/(k+'.csv'))==d for k,d in doc['files'].items())
    previous={(r['kind'],r['part'],r['rule']):r for r in read(prior/'means.csv')}
    # Resolve all policy choices before loading the assessment outcomes.
    options,e5=policy.gate.access()
    keys=sorted(options)
    memory,_=policy.rank.queries()
    records=collections.defaultdict(list)
    assignments={};sources={}
    for kind in 'OA':
        spec=load(gate.prompts.loc(m))['info'][kind]
        assert spec['keys']==hx(keys)
        rules,proof,fees=selectors(m,kind,draws)
        sources.update(proof);records['cost'].extend(fees)
        names,cert,scores,bits=readout.collect(m,draws,kind)
        assert all(doc['evidence'][b]==d for b,d in cert.items())
        route=[names.index(hx(memory[options[k]['E']['source']]['action']))for k in keys]
        def look(v):return np.transpose(bits[v][:,:6,route],(2,0,1))
        ack=np.asarray([[options[k]['E']['choice'][v]for v in FITS]for k in keys])
        assignments[kind]=(rules,look('center'),look('blank'),np.broadcast_to(ack[:,None,:],look('blank').shape))
    info,pair,raw,_,packet=policy.data(m,draws,keys)
    for kind in 'OA':
        selected,switch=choose(raw[kind],*assignments[kind])
        for part in ('all','paired','novel'):
            sub={k:a for k,(a,n)in info.items()if part=='all'or(pair[a][1]>=0 and (part=='paired'or n))}
            apis=sorted(set(sub.values()))
            assert (len(apis),len(sub))=={'all':(50,1169),'paired':(36,833),'novel':(24,176)}[part]
            avg,w=policy.matrix(apis,pair,keys,sub)
            base=dict(model=m,kind=kind,part=part,n=len(sub),tools=len(apis))
            sims={}
            for k,arr in selected.items():
                sims[k]=w@(avg@arr[...,0].reshape(len(keys),-1))
                means=avg@arr.mean(axis=(1,2))
                for l,metric in enumerate(policy.M[1:],1):
                    records['details'].append(dict(**base,rule=k,metric=metric,value=means[:,l].mean()))
                if k in switch:
                    for z in ('archive','entropy','log'):
                        p=switch[k]!=switch[z]
                        records['conflict'].append(dict(**base,rule=k,anchor=z,**interval(w@(avg@p.mean(axis=(1,2))))))
            for name,left,right in [('best','positive','negative'),('Bbest','Bpos','Bneg')]:
                sims[name]=np.maximum(sims[left],sims[right])
                oracle=np.maximum(selected[left][...,0],selected[right][...,0])
                goal='either'if name=='best'else'Beither'
                sims[goal]=w@(avg@oracle.reshape(len(keys),-1))
                assert np.all(sims[goal]+1e-9>=sims[name])
            for k,name in [('best','best'),('coin','half'),('Bcoin','Bhalf'),('archive','center'),('blank','blank'),('log','route')]:
                for l,v in interval(sims[k].mean(axis=1)).items():assert abs(v-float(previous[kind,part,name][l]))<1e-10
            for k,s in sims.items():
                upper=sims['Beither']if k.startswith('B')else sims['either']
                assert np.all(s<=upper+1e-9)
                records['means'].append(dict(**base,rule=k,**interval(s.mean(1))))
                for l,(d,v)in enumerate(itertools.product(draws,FITS)):
                    records['fits'].append(dict(**base,rule=k,draw=d,assignment=v,value=s[0,l]))
                for other in ('archive','entropy','best','Bcoin','B.entropy'):
                    if k==other:continue
                    records['effects'].append(dict(**base,rule=k,baseline=other,**interval((s-sims[other]).mean(1))))
            print('verified',m,kind,part,flush=True)
    dest=OUT/m;dest.mkdir(exist_ok=False,parents=True)
    files={k:write(dest/(k+'.csv'),v)for k,v in records.items()}
    print('sealed',put(dest/'checked.json',dict(files=files,code=sha(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
              e5=e5,predictions=sources,choices=sha(prior/'checked.json'),scores=packet)),flush=True)
if __name__=='__main__':os.umask(0o077);evaluate(*sys.argv[1:])
