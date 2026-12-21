"""Independently execute every 296 request plan over the committed subset of neural returns."""
import sys,time,argparse
import numpy as np
from device_policy import (ARMS,checkpoint,compact,stamp,setup,source,sha,read,folder,AREACODES,checks,
            rollout,text)
from api_bank import completed,verify
from graph_engine import references
from budget_prep import TOOL,ROOT
from api_report import save
from score_cert import squash,predict
from mask_agent import profile
from collections import defaultdict
def replay(m,a,policy,tag,labels=True):
    tic=time.monotonic()
    name=stamp(m,a,policy,tag);d=completed(name)
    args=read(d/'args.json')
    assert (args['size'],args['area'],args['practice'],args['tag'])==(m,a,policy,tag)
    hh=verify(d,['lmcore.py']+[p.name for p in source()if p.suffix=='.py'])
    assert all(sha(p)==sha(d/'code'/p.name)==hh[p.name]for p in source())
    dev,data,info,states=setup(m,a,policy)
    mm=read(d/'done.json')
    assert mm['name']==name and mm['readout']<.2 and mm['adapter']==sha(checkpoint(m,a,policy))
    assert info['cal']==mm['cal']and mm['bank']==sha(folder(m,a,policy)/'meta.json')
    assert len(mm['monitor'])==len(args['schedules'])*len(args['variants'])*len(ARMS)*args['repeats']
    base={};actual={};result=[];allcalls={};history={}
    for v in mm['monitor']:
        kind,key,j,arm=(v[k]for k in ('schedule','variant','repeat','arm'))
        root=(kind,key)
        assert root+(j,arm)not in history
        stem=f'{kind}_{key}_{j}_{arm}';assert stem==v['stem']
        p,q,dest=[d/(stem+z)for z in ('.npz','.json','_index.json')]
        assert (sha(p),sha(q),sha(dest))==(v['scores'],v['decisions'],v['index'])
        with np.load(p)as z:
            ret=[z['names'],z['wires']]
        ix=read(dest)
        pointer=[0]
        def ask(keys,stage):
            n=pointer[0]
            assert v['stages'][stage]['stage']==stage
            assert ix[n:n+len(keys)]==[[u,list(e)]for u,e in keys]
            assert len(keys)==v['stages'][stage]['probes']
            pointer[0]+=len(keys)
            return ret[stage]
        decision,calls,values,s,meta=rollout(dev,*states[key],mm['cal'],arm,ask)
        out=compact(decision,dev)
        assert out==read(q)and meta['queries']==pointer[0]==len(ix)==v['queries']==v['record']['queries']
        assert all(v['record'][k]==meta[k]for k in ('n0','n1'))
        table={q:v0 for q0,v1 in zip(calls,values)for q,v0 in zip(q0,v1)}
        assert len(table)==len(ix)
        if not j and arm=='dense':
            base[root]=[out,table]
        audit=checks(dev,calls,values,decision,base[root])
        assert v['audit']==audit
        # Audit a full completion respecting every issued score, also when numerical kernels have
        # produced a different return at a different batch shape. Keep those differences in audit.
        zeros={u:np.zeros_like(b.ids,dtype=float)for u,b in dev.items()}
        merged={**base[root][1],**table}
        for (u,e),x in merged.items():zeros[u][e]=x
        cheap,width=states[key]
        expected={'dense':'full','struct':'smooth','act':'act','teach':'teach'}[arm]
        n=0
        for u,b in dev.items():
            y=width[u]*squash(zeros[u],mm['cal'],1.)
            z0,z1,c=profile(b,cheap[u],width[u],y)
            assert (z0,z1)==(decision[0][u],decision[1][u])
            n+=c[expected]
        assert n==len(ix)
        rate=dict(size=m,area=a,policy=policy,tag=tag,schedule=kind,variant=key,repeat=j,arm=arm,
             **v['record'],tokens=sum(q['tokens']for q in v['stages']),padded=sum(q['padded']for q in v['stages']),
             elapsed=sum(q['wall']for q in v['stages']),**audit)
        history[root+(j,arm)]=decision
        result.append(rate)
    assert sum(x['tokens']for x in result)<=mm['counts']['eval']and not mm['counts']['train']
    print('verified',name,len(result),sum(x['queries']for x in result),len(dev)*len(result),round(time.monotonic()-tic,1),flush=True)
    if not labels:return result
    refs=references(AREACODES[a],'dev',dev)
    cases=[];details=[]
    for rec in result:
        kind,key,j,arm=(rec[k]for k in ('schedule','variant','repeat','arm'))
        zz,links=history[(kind,key,j,arm)]
        cheap=states[key][0]
        specs={k:rec[k]for k in ('size','area','policy','tag','schedule','variant','repeat','arm')}
        outcomes=[]
        for u,b in dev.items():
            v=refs[u]
            correct=(v['nodes'],v['links'])
            outcomes.append(dict(**specs,uid=u,task=v['group'],n=b.n,tools=int(zz[u]==v['nodes']),
                joint=int((zz[u],links[u])==correct),alone=int(predict(b,cheap[u])==correct)))
        cases.extend(outcomes)
        rec.update({k:np.mean([z[k]for z in outcomes])for k in ('tools','joint','alone')})
        comp=next(z for z in result if (z['schedule'],z['variant'],z['repeat'],z['arm'])==(kind,key,j,'dense'))
        rec.update(share=rec['queries']/comp['queries'],tshare=rec['tokens']/comp['tokens'],
          padshare=rec['padded']/comp['padded'],speed=comp['wall']/rec['wall'],neural=comp['elapsed']/rec['elapsed'])
        details.append(rec)
        print(name,kind,key,j,arm,*[round(rec[k],4)for k in
             ('joint','alone','share','tshare','speed','wall','maxdiff','mismatch','flips')],flush=True)
    save(TOOL/f'{name}_summary.csv',details)
    save(TOOL/f'{name}_cases.csv',cases)
    return details
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('m');p.add_argument('a');p.add_argument('policy');p.add_argument('tag')
    args=p.parse_args();replay(args.m,args.a,args.policy,args.tag)

