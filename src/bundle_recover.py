"""Additional paid action after matched acquisition. All masks and answers are evaluator-only."""
from collections import defaultdict
import numpy as np,json,sys
from catalog_models import guides
from bundle_plan import prep,go,read,load,dumpcsv,tie
from lesson_cycle import pos
def run(learners,tag):
    data=prep('olmo7')
    samples=load(data/'manifest.json')
    truth=read('answers')
    detectors=guides(learners)
    detectors={k:v for k,v in detectors.items()if not k.endswith('_32')}
    keys=list(detectors)+['uniform','perfect']
    tables=[];sums=defaultdict(lambda:defaultdict(list))
    for r in samples:
        i=r['i'];db=r['db'];y=r['hit']
        required=set(truth[str(i)]['relations'])
        if not required:continue
        extra=required-{y}
        cycle=r['cycle'];spec=r['anchors'],cycle
        n=len(cycle)+2
        perm=tie(db,n)
        rows=[]
        for v in detectors.values():rows.append(v[db][r['u']])
        order=perm[np.argsort(-np.array(rows)[:,perm],axis=1,kind='stable')]
        ranks=pos(order)
        fields=np.arange(n)==y
        mask=np.isin(np.arange(n),list(required))
        metrics=[]
        for direction in (1,-1):
            logs=[go(spec,j,direction,b,fields)for j in (0,1)for b in range(n-2)]
            seen=np.array([[k in u for k in range(n)]for u in logs],bool)
            assert seen[:,y].all()
            open_count=(~seen).sum(1)
            rem=(mask&~seen).sum(1)
            ready=(rem==0)
            close=(rem==1)
            chosen=np.where(seen[:,None,:],n,ranks[None,:,:]).argmin(2)
            good=mask[chosen].astype(float)
            chance=1/np.maximum(open_count,1)
            gain=np.column_stack([good,chance,np.ones(len(seen))])*close[:,None]
            solved=gain+ready[:,None]
            one=np.ones(len(keys))
            means=np.stack([one*ready.mean(),one*close.mean(),gain.mean(0),solved.mean(0),one*(open_count>0).mean()],axis=1)
            metrics.append(means)
            if len(required)==len(extra)==2:
                # Full-budget oracle switches the sign on every question.
                assert abs(np.mean((seen[:,mask]).sum(1))-(means[-1,0]+means[-1,3]))<1.e-8
        f,b=metrics
        assert abs(f[0,-1]-b[0,-1])<1.e-8
        if len(required)==len(extra)==2:assert abs((f[-1,0]-b[-1,0])+(f[-1,3]-b[-1,3]))<1.e-8
        for key,used in [('all',True),('outside',len(extra)>=2),('two',len(required)==len(extra)==2),('one',len(required)==1)]:
            if used:sums[key][db].append(np.stack(metrics))
    rng=np.random.default_rng(264)
    output=[];details=[]
    for group,collection in sums.items():
        names=sorted(collection)
        bydb=np.stack([np.mean(collection[s],0)for s in names])
        f=bydb[:,0];b=bydb[:,1]
        total=sum(len(t)for t in collection.values());n=len(names)
        x=f[:,:,3]-b[:,:,3]
        dx0=f[:,:,0]-b[:,:,0]
        flip=x-dx0
        w=rng.multinomial(n,[1./n]*n,size=8000)/n
        c1,c2=np.quantile(w@x,[.025,.975],axis=0)
        l1,l2=np.quantile(w@flip,[.025,.975],axis=0)
        for k,g in enumerate(keys):
            for j,s in enumerate(names):
                details.append(dict(group=group,model=g,db=s,n=len(collection[s]),first=f[j,k,0],other=b[j,k,0],
                      after=f[j,k,3],reverse=b[j,k,3],oneleft=f[j,k,1],oneleft_rev=b[j,k,1],
                      gain=f[j,k,2],rev_gain=b[j,k,2]))
            meanx=x[:,k].mean()
            prev=dx0[:,k].mean()
            p0=x[:,-2].mean()
            need=(f[:,k,1]+b[:,k,1]).sum()
            hit=(f[:,k,2]+b[:,k,2]).sum()
            rate=hit/need if need>0 else 0.
            row=dict(group=group,model=g,dbs=n,n=total,before=prev,after=f[:,k,3].mean(),reverse=b[:,k,3].mean(),
                   delta=meanx,lo=c1[k],hi=c2[k],interaction=flip[:,k].mean(),ilo=l1[k],ihi=l2[k],
                   oneleft=need/(2*n),fill=rate,homogeneous=prev*(1.-2*rate),
                   uniform_mixture=p0/(p0-meanx)if p0*meanx<0 else '',extra=f[:,k,4].mean())
            output.append(row)
            if group=='two':print(g,total,n,*(round(float(row[v]),5)for v in ('before','after','reverse','delta','lo','hi','fill','homogeneous')),flush=True)
    dumpcsv(data/f'recover264_{tag}_summary.csv',output)
    dumpcsv(data/f'recover264_{tag}_detail.csv',details)
if __name__=='__main__':
    run([x.split('/')for x in sys.argv[2:]],sys.argv[1])
