"""Explain a small retrospective discrepancy in queried rehearsal bits without changing predictions."""
import sqlite3,sys,os,collections
import testing865 as study
from testing865 import ROOT,Path,load,hx,put,sha,policy,read,write,interval,FITS,train
import numpy as np
OUT=ROOT/'results/program/873'
def run(m):
    d='123'if m=='olmo7'else'1'
    previous=study.OUT/m;cert=load(previous/'checked.json')
    assert all(sha(previous/(k+'.csv'))==h for k,h in cert['files'].items())
    ref={(r['kind'],r['rule'],r['baseline']):r for r in read(previous/'effects.csv')if r['part']=='all'}
    means={(r['kind'],r['rule']):r for r in read(previous/'means.csv')if r['part']=='all'}
    decisions,idx=policy.gate.access();keys=sorted(decisions)
    archive,_=policy.rank.queries()
    info,pair,raw,_,old=policy.data(m,d,keys)
    truth={k:a for k,(a,_)in info.items()}
    apis=sorted(set(truth.values()));assert len(apis)==50
    avg,w=policy.matrix(apis,pair,keys,truth)
    found=[hx(archive[decisions[k]['E']['source']]['action'])for k in keys]
    assigned=np.array([int(pair[q][1]>=0)for q in found])
    right=np.array([int(t==truth[k])for k,t in zip(keys,found,strict=True)])
    log=np.asarray([[decisions[k]['E']['choice'][v]for v in FITS]for k in keys])[:,None,:]
    amap=[train.assignments(v)for v in FITS]
    assert np.all(log[assigned==0]==1)
    records=collections.defaultdict(list)
    def save(table,name,x,**rows):
        assert x.shape==(10001,)
        records[table].append(dict(model=m,kind=h,metric=name,**rows,**interval(x)))
    for h in 'OA':
        labels,certs,_,bits=study.collect(m,d,h)
        assert all(cert['evidence'][q]==v for q,v in certs.items())
        arr=raw[h][:,:,:6,:,0];plus,minus=arr[:,:,:,1],arr[:,:,:,0]
        actual=np.array([[s.get(truth[k],{}).get('sign',0)for s in amap]for k in keys])[:,None,:]
        def dec(sign):return np.where(sign>0,plus,minus)
        def route(names):return bits['center'][:,:6,[labels.index(z)for z in names]].transpose(2,0,1)
        inferred=route(found);correct=route([truth[k]for k in keys])
        mask=assigned[:,None,None]
        def perfit(x):
            y=np.broadcast_to(x,plus.shape).reshape(len(keys),-1)
            return w@(avg@y)
        def result(x):return perfit(x).mean(1)
        history=dec(log);agent=dec(inferred)
        u=perfit(agent-history)
        for p,v in interval(u.mean(1)).items():
            assert abs(v-float(ref[h,'center','route'][p]))<1e-10
        scores=dict(history=history,archive=agent,fill=dec(np.where(mask,log,inferred)),
                    replace=dec(np.where(mask,inferred,log)),oracle=dec(correct))
        assert np.array_equal(scores['fill']+scores['replace'],history+agent)
        assert np.allclose(perfit(scores['fill']-history)+perfit(scores['replace']-history),u)
        for r,x in scores.items():
            save('systems',r,result(x))
            save('changes',r,result(x-history))
        assert abs(result(agent)[0]-float(means[h,'center']['value']))<1e-10
        assert abs(result(history)[0]-float(means[h,'route']['value']))<1e-10
        addition=0;mass=0
        for bit in (1,0):
            for match in (1,0):
                cut=((right==match)&(assigned==bit))[:,None,None]
                fields=dict(logged=bit,right=match,n=int(cut.sum()))
                keys_mass=result(cut)
                addition=addition+perfit(cut*(agent-history));mass=mass+keys_mass
                for name,x in [('mass',cut),('swaps',cut*(inferred!=log)),('gain',cut*(agent>history)),
                            ('loss',cut*(agent<history)),('net',cut*(agent-history))]:
                    save('terms',name,result(x),**fields)
        assert np.allclose(addition,u)and np.allclose(mass,1)
        # The contrast below places the weight on the true earlier tools and never indexes a retrieval decision.
        selected={k:a for k,a in truth.items()if pair[a][1]>=0}
        grp,weight=policy.matrix(sorted(set(selected.values())),pair,keys,selected)
        assert len(selected)==833 and len(grp)==36
        for detector in ('blank','center'):
            same=bits[detector][:,:6,[labels.index(truth[k])for k in keys]].transpose(2,0,1)==actual
            diff=dec(actual)-dec(-actual)
            def avgtool(x):return weight@(grp@x.mean(axis=(1,2)))
            full=avgtool(diff)
            assert np.allclose(avgtool(diff*same)+avgtool(diff*~same),full)
            assert np.allclose(avgtool(same)+avgtool(~same),1)
            for name,x in [('agreement',same),('gain_correct',diff*same),('gain_wrong',diff*~same),('total',diff)]:
                save('tool',name,avgtool(x),rule=detector)
    p=OUT/m;p.mkdir(parents=True,exist_ok=False)
    print('sealed',m,put(p/'checked.json',dict(files={k:write(p/(k+'.csv'),rows)for k,rows in records.items()},
        job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),plan=sha(ROOT/'notes/873_pre.md'),source=sha(previous/'checked.json'))))
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)
