"""Paired skill and size contrasts. Keep training-seed variation separate from task sampling."""
from shop_summary import boot
from factor307 import ROOT,D,read,write
from shop_world import sha
import csv,json,sys,numpy as np
T=(3581,3582,3583)
MET=('joint','nodes','path','jointtree','edgefrac')
A,B='B_common','request'
def grade(area,size,study,seed):
    prefix=f'lessons{study}_7_{area}_{size}_{seed}'
    info=json.loads((D/(prefix+'.json')).read_text())
    def get(k):
        p=D/(prefix+'_'+k+'.csv')
        assert sha(p)==info['files'][k]
        return read(p)
    costs,rows=get('summary'),get('cases')
    ids=[(v['uid'],v['toolset'],v['size'])for v in rows]
    obs={c['key']:np.array([[float(r[c['key']+'_'+m])for m in MET]for r in rows])for c in costs}
    for c in costs:
        x=obs[c['key']]
        assert np.allclose(x.mean(axis=0),[float(c[m])for m in MET],atol=1.e-10)
        assert np.array_equal(x[:,0],x[:,1]*x[:,2])
    return ids,obs,costs
def main(study,area):
    certify=None;col={};time=[];est=[]
    for size in (1,7):
        for u in ([358]if study==358 else [358,361]):
            for s in ([T[0]]if u==358 else T):
                ids,obs,c=grade(area,size,u,s)
                if certify is None:certify=ids
                assert certify==ids
                for key,mat in obs.items():
                    tag=(size,key,s)
                    assert tag not in col
                    col[tag]=mat
                time.extend(c)
    groups=np.array([u[1]for u in ids])
    roles=json.loads((D/f'roles361_7_{area}.json').read_text())['counts']
    def estimate(seed,pairs,mode):
        seeds=T if seed=='avg'else [seed]
        X={}
        for size in (1,7):
            for left,right in pairs:
                a=np.mean([col[size,left,t]for t in seeds],axis=0)
                b=np.mean([col[size,right,t]for t in seeds],axis=0)if right else np.zeros_like(a)
                X[size,left,right]=a-b
                if right:
                    # Exact Shapley decomposition of the paired product difference.
                    parts=np.mean([.5*(col[size,left,t][:,[1,2]]-col[size,right,t][:,[1,2]])*(col[size,left,t][:,[2,1]]+col[size,right,t][:,[2,1]])for t in seeds],axis=0)
                    assert np.allclose(parts.sum(axis=1),a[:,0]-b[:,0])
                    X[size,left,right]=np.column_stack([a-b,parts])
        for left,right in pairs:X['int',left,right]=X[7,left,right]-X[1,left,right]
        for met,v in enumerate(MET+('by_nodes','by_path')):
            y={f'{size}|{l}|{r}':a[:,met] for (size,l,r),a in X.items()if a.shape[1]>met}
            if not y:continue
            for line in boot(y,groups):
                z,l,r=line.pop('contrast').split('|')
                out=dict(domain=area,seed=seed,learner=z,left=l,right=r,metric=v,group=mode,**line)
                est.append(out)
                if v=='joint'and r==B and l==A:
                    print(area,seed,z,*[round(out[k]*100,3) for k in ['mean','low','high']])
    estimate(T[0],[(k,'')for k in dict.fromkeys(q[1]for q in col)]+[(A,k)for k in (B,'P_common','B_w','B_r','uniform')]+[('B_r',B),('B_w',B),('uniform',B)],'pilot')
    if study==361:
        # Four core cells. BR means common examples under the by-request quota.
        estimate(T[0],[('BR',B),(A,'RB'),('Bhalf','Rhalf'),('BR',A),(B,'RB'),('Bhalf',A),('Rhalf','RB'),('BR','Bhalf'),(B,'Rhalf'),
             ('opt',B),('opt','BR'),('opt','iid'),('iid',B),('opt',A),('RB','BR')],'roles')
        for s in T[1:]+('avg',):estimate(s,[(A,''),(B,''),(A,B)],'repeat')
    for c in time:
        z=roles.get(c['key'],['','',''])
        c.update(n_node=z[0],pairs=z[1],questions=z[2])
    write(D/f'roles{study}_{area}_cost.csv',time)
    write(D/f'roles{study}_{area}_diff.csv',est)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
