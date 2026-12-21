"""339. Average matched recipients over fixed seeds before bootstrap by held-out tool set."""
from factor307 import read,write
from graph_engine import OUT,ROOT
from shop_summary import boot
import sys,numpy as np
def load(c,s,a,t,seed):
    label=f'deep339_{c}_{a}_336_{s}_{seed}_{t}'
    def table(name):return read(OUT/(label+'_'+name+'.csv'))
    rows=table('cases')
    tab=[{x['uid']:x for x in rows if x['key']==k}for k in ('UP','UL')]
    assert list(tab[0])==list(tab[1])and len(rows)==len(tab[0])*2
    ids=list(tab[0]);g=[x['toolset']for x in tab[0].values()]
    assert all(tab[1][u]['toolset']==h for u,h in zip(ids,g))
    val={k:np.asarray([[float(x[k])for x in y.values()]for y in tab])for k in ('joint','nodes','first','path')}
    cost=table('cost');assert [x['key']for x in cost]==['UP','UL']and all(int(r['steps'])==96 and int(r['draws'])==1536 for r in cost)
    return ids,g,val,cost
def grade(a,t,sizes,tag,seeds):
    effects={};report=[];token=[];skips=[];labels={}
    for c,s in sizes:
        cells=[]
        for j in seeds:
            ids,g,val,cost=load(c,s,a,t,j)
            if labels:assert labels==dict(zip(ids,g))
            else:labels=dict(zip(ids,g))
            cells.append(val)
            for row in cost:token.append(dict(tag=t,**row))
            info=dict(c=c,s=s,a=a,t=t,seed=j,same=int(cost[0]['same']))
            for k,v in val.items():info.update({k+'_P':v[0].mean(),k+'_B':v[1].mean(),k+'_delta':(v[1]-v[0]).mean()})
            report.append(info)
        for k in val:
            x=np.stack([q[k]for q in cells]).mean(0)
            effects[c+s+'_'+k]=x[1]-x[0]
            effects[c+s+'_'+k+'_P']=x[0]
            effects[c+s+'_'+k+'_B']=x[1]
        print('seed gaps',a,t,c,s,*[round((q['joint'][1]-q['joint'][0]).mean()*100.,3)for q in cells],flush=True)
    if set(sizes)==set(('11','17','71','77')):
        for k in val:
            x,y,z,w=[effects[q+'_'+k] for q in ('11','17','71','77')]
            effects['average_'+k]=(x+y+z+w)*.25
            effects['bigger_source_'+k]=.5*(z+w-x-y)
            effects['bigger_recipient_'+k]=.5*(y+w-x-z)
            effects['interaction_'+k]=w-z-y+x
    groups=boot(effects,g)
    for row in groups:
        if row['contrast'].endswith('_joint'):print('effect',a,t,row['contrast'],*[round(row[k]*100.,3)for k in ('mean','low','high')],flush=True)
    cases=[dict(uid=u,toolset=g[i],**{k:v[i]for k,v in effects.items()})for i,u in enumerate(ids)]
    for k,rows in [('groups',groups),('seeds',report),('cases',cases),('cost',token)]:
        p=OUT/f'reps339_{a}_{t}_{tag}_{k}.csv'
        assert not p.exists(),p
        write(p,rows)
if __name__=='__main__':
    grade(sys.argv[1],sys.argv[2],['11','17','71','77'],sys.argv[3],list(map(int,sys.argv[4:])))
