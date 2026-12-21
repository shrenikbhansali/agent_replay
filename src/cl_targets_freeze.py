"""Store assignments without consulting the true preferences, then score them separately."""
from cl_targets import *
from cl_delta_report import save,grouped,DEST
def freeze():
    EXPT.mkdir(exist_ok=True,parents=True)
    raw=[]
    for m,s,h in product(('olmo1','olmo7'),SEEDS,(0,1)):
        pre,digest,parent,ph=source(m,s,h)
        ll=pre[:,:,1]-pre[:,:,0]
        fixed=np.tile(infer_pair(pre),(N//2,1))
        assert np.array_equal(fixed,panel_targets('fixed',ll))
        for k in VARIANTS:
            p=panel_targets(k,ll)
            assert p.shape==(N,8)and np.isfinite(p).all()
            if k not in ('center','safecenter'):assert np.abs(p.sum(1)-4).max()<1e-10
            if k=='protect':assert np.array_equal(p,fixed)
            if k=='safecenter':assert np.array_equal(p,panel_targets('center',ll))
            if k not in ('frozen','local'):assert np.array_equal(p[2:],p[:-2])
            # This deterministic additive offset varies by display but is shared by customers.
            off=np.asarray([3*np.sin(t)for t in range(N)])[:,None]
            assert np.allclose(panel_targets(k,ll+off),p,rtol=0,atol=1e-10)
            path=student_file(m,s,h,k)
            np.save(path,p,allow_pickle=False)
            raw.append(dict(model=m,seed=s,h=h,arm=k,evidence=digest,parent=parent,parent_sha=ph,
                        target=sha(path),meal=fp(base.stream(s))))
    assert len(raw)==72
    save(EVID,raw)
    print('frozen',sha(EVID),len(raw),flush=True)
def diagnostics():
    # Opens private labels for evaluation only. Never writes to the training directory.
    target=DEST/'target_start'
    out=[]
    for m,s,h in product(('olmo1','olmo7'),SEEDS,(0,1)):
        people=register(s)['old']
        for k in VARIANTS:
            p,rec=storefile(m,s,h,k)
            p=p.reshape(-1,2,8)
            for j,d in enumerate(DOMAIN):
                truth=np.array([policy(s,h)[u,d]for u in people])
                y=p[:,j]
                best=(y>.5).astype(int)
                hard=best==truth
                freq=best.mean(0)
                swap=(best[:-1]!=best[1:]).mean(0)
                diffs=2*freq*(1-freq)*len(y)/(len(y)-1)
                q=np.where(truth==1,y,1-y)
                for u,name in enumerate(people):
                    out.append(dict(model=m,seed=s,h=h,arm=k,domain=d,u=name,target=truth[u],
                        accuracy=hard[:,u].mean(),score=q[:,u].mean(),top=np.max([y[:,u],1-y[:,u]],axis=0).mean(),
                        probability=freq[u],flip=swap[u],different=diffs[u],uniform=int(diffs[u]==0),
                        majority=int((freq[u]>.5)==truth[u]),tie=int(freq[u]==.5)))
    cols='accuracy score top probability flip different uniform majority tie'.split()
    split=list(grouped(out,['model','seed','arm'],cols))
    mean=list(grouped(split,['model','arm'],cols,True))
    for tag,data in [('clients',out),('split',split),('mean',mean)]:save(target/(tag+'.csv'),data)
    for r in mean:
        if r['arm']!='safecenter':
            print(r['model'],r['arm'],*[round(r[t]*100,2)for t in ['accuracy','score','top','different','majority','tie']])
if __name__=='__main__':
    freeze()
    diagnostics()
