"""338. Analyze mean over resampling at each test task before bootstrap by tool set."""
from graphslate import OUT,ROOT,sha,read,load,AREACODES
from graphonestats import world
from structstats import score
from graph_engine import boards,references
from factor307 import write
from shop_summary import boot
from gifts import location,get,digest,schedules
import sys,numpy as np
def one(c,s,a,t):
    pat=f'gift338_{c}_{s}_{a}_{t}'
    d,=[d for d in (ROOT/'runs').glob(pat+'_*')if (d/'verified.json').exists()]
    v=read(d/'verified.json');data=read(d/'complete.json')
    assert v['src']==sha(d/'complete.json')and v['code']==sha(ROOT/'src'/'giftcheck.py')
    assert data['gift']==sha(location(c,a))
    z,T=load(s,a);y,g,n=world(z,'dev')
    area=AREACODES[a];ref=references(area,'dev',boards(area,'dev'))
    assert list(ref)==z['dev']
    raw=[];grades={};scores={};buffer={}
    for rule,i,col,plans in schedules(get(c,a)):
        key=f'{rule}_{i}_{col}'
        code=digest(plans);assert data['info'][key]==code
        r=data['evals'][code]
        q=v['cases'][code]
        if code not in buffer:
            path=d/(r['key']+'.json')
            assert sha(path)==r['dev']
            buffer[code]=score(ref,read(path))
        exact,nodes,edges=buffer[code]
        grades.setdefault((rule,col),[]).append(exact)
        raw.append(dict(c=c,s=s,a=a,rule=rule,draw=i,source=col,n=len(plans),code=code,success=exact.mean(),
                  nodes=nodes.mean(),edge=edges.mean(),wins=int(exact.sum()),mismatch=q['mismatch'],loss=q['value'],gradient=r['gradient']))
    effects={};means={};rows=[]
    for rule in ['all','both','exclusive','length','random']:
        P,B=[np.stack(grades[rule,col])for col in ('P','B')]
        meanP,meanB=P.mean(0),B.mean(0)
        diff=(B-P).mean(0);dif=(B-P).mean(1)
        means[rule+'_P']=meanP;means[rule+'_B']=meanB
        effects[rule]=diff
        if rule not in ('all','both'):effects['volume_'+rule]=effects['all']-diff
        if rule=='both':assert np.array_equal(P,B)
        if 'both_P'in means and rule!='both':
            effects['gain_'+rule+'_P']=meanP-means['both_P']
            effects['gain_'+rule+'_B']=meanB-means['both_P']
        rows.append(dict(c=c,s=s,a=a,rule=rule,draws=len(P),P=meanP.mean(),B=meanB.mean(),mean=float(dif.mean()),
                 sd=np.std(dif,ddof=1)if len(dif)>1 else 0.,p05=np.quantile(dif,.05),p95=np.quantile(dif,.95),pos=int((dif>0.).sum())))
    groups=boot(effects,g)
    for v in groups:
        if v['contrast']in ['all','exclusive','length','random','volume_exclusive']:
            print('effect',c,s,a,v['contrast'],*[round(v[k]*100,3)for k in ('mean','low','high')],flush=True)
    cases=[dict(uid=u,group=t,n=int(k),**{w:x[i]for w,x in means.items()})for i,(u,t,k)in enumerate(zip(z['dev'],g,n))]
    for key,table in [('cases',cases),('raw',raw),('summary',rows),('groups',groups)]:
        dst=OUT/(pat+'_'+key+'.csv');assert not dst.exists()
        write(dst,table)
if __name__=='__main__':
    for k in sys.argv[1:]:one(*k,'v1')
