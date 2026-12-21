"""Paired changes in actual answer correctness as the agent gains another opportunity to inspect."""
from collections import defaultdict
import csv,sys
import numpy as np
from follow_plan import prep,origin,load,models,ARMS,read
from skill_search import dumpcsv
METRICS=['closed','open','coverage','any','fraction','valid','calls','input','decoded']
def score(doc,x,R):
    assert x['key']==doc['key'][x['arm']]
    observed=doc['log'][x['arm']]
    assert len(observed)==int(x['calls'])
    ov=len(R.intersection(observed))
    return [int(x['local']),int(x['eq']),float(ov==len(R)),float(ov>0),ov/max(1,len(R)),int(x['valid']),
               len(observed),int(x['inp']),int(x['generated'])]
def run(v):
    d=origin('olmo7')
    o=prep(v)
    current=load(o/'manifest.json')
    no=load(d/'manifest.json')
    def results(folder):
        with (folder/'olmo7_executions.csv').open()as f:return {(int(s['i']),s['arm']):s for s in csv.DictReader(f)}
    old=results(d);new=results(o)
    trained=models(v)
    conditions=['none']+trained
    assert len(new)==4*len(current)*len(trained)and len(current)==len(no)
    truth=read('answers')
    per=defaultdict(lambda:defaultdict(list))
    for base,more in zip(no,current):
        i=more['i'];db=more['db'];a=more['hit']
        assert all(more[k]==base[k]for k in ('i','db','hit','g','u'))
        R=set(truth[str(i)]['relations']);b=len(R-{a})
        x=[]
        for model in conditions:
            one=[]
            for arm in ARMS:
                if model=='none':row=score(base,old[i,arm],R)
                else:
                    k=model+'_'+arm
                    assert more['log'][k][:len(base['log'][arm])]==base['log'][arm]
                    row=score(more,new[i,k],R)
                one.append(row)
            x.append(np.array(one).reshape(2,2,-1).mean(1))
        mat=np.stack(x)
        assert np.all(mat[:,0,6]==mat[:,1,6])and np.all(mat[1:,0,6]==mat[1,0,6])
        assert abs(mat[0,0,4]-mat[0,1,4])<1.e-9
        for group,yes in [('all',True),('outside',b>=2),('two',b==len(R)==2),('less',b<2),('single',len(R)==1),
            ('valid',old[i,'forward0']['oracle']=='ok'),('nonempty',int(old[i,'forward0']['nonempty']))]:
            if yes:per[group][db].append(mat)
    rows=[];results2=[];pairs=[]
    rng=np.random.default_rng(264)
    for group,container in per.items():
        names=sorted(container);n=len(names)
        subjects=sum(len(x)for x in container.values())
        z=np.stack([np.mean(container[g],axis=0)for g in names])
        mean=z.mean(axis=0)
        delta=z[:,:,0]-z[:,:,1]
        w=rng.multinomial(n,[1/n]*n,size=8000)/n
        for j,key in enumerate(conditions):
            for l,metric in enumerate(METRICS):
                vals=delta[:,j,l]
                for t,db in enumerate(names):
                    rows.append(dict(group=group,model=key,metric=metric,db=db,n=len(container[db]),
                       forward=z[t,j,0,l],reverse=z[t,j,1,l],gap=vals[t]))
                ar=np.stack([vals,vals-delta[:,0,l]],axis=1)
                lo,hi=np.quantile(w@ar,[.025,.975],axis=0)
                out=dict(group=group,model=key,metric=metric,dbs=n,n=subjects,forward=mean[j,0,l],reverse=mean[j,1,l],
                       gap=ar[:,0].mean(),lo=lo[0],hi=hi[0],change=ar[:,1].mean(),clo=lo[1],chi=hi[1])
                results2.append(out)
                if group in ('all','two')and metric in ('closed','open','coverage'):
                    print(group,key,metric,*(round(out[k],5) for k in ('forward','reverse','gap','lo','hi','change','clo','chi')))
                for m,against in enumerate(conditions[:j]):
                    comp=np.c_[z[:,j,0,l]-z[:,m,0,l],z[:,j,1,l]-z[:,m,1,l],delta[:,j,l]-delta[:,m,l]]
                    lft,rgt=np.quantile(w@comp,[.025,.975],axis=0)
                    p=dict(group=group,model=key,ref=against,metric=metric,dbs=n,n=subjects)
                    for u,q in enumerate(['forward','reverse','difference']):
                        p[q]=comp[:,u].mean();p[q+'_lo']=lft[u];p[q+'_hi']=rgt[u]
                    pairs.append(p)
    for tag,values in [('schemas',rows),('scores',results2),('comparisons',pairs)]:dumpcsv(o/f'follow264_{tag}.csv',values)
    print('verified',v,len(current),len(new),len(results2))
if __name__=='__main__':run(sys.argv[1])
