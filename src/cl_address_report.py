"""Evaluation only. Decoders do not see audit keys or pairs. Work per visible memory, before optional review guard."""
from cl_address import *
from cl_delta import COHORTS,DSETS,SEEDS,indicators
from cl_delta_report import endpoint,save,grouped,RUNS,DEST

def decisions(old,post,vals,mats,z):
    n=len(old)
    blank0=np.broadcast_to(old[:,:1,:],(n,4,3)).reshape(-1,3)
    blank=np.broadcast_to(post[:,:1,:],(n,4,3)).reshape(-1,3)
    pre=old[:,1:,:].reshape(-1,3)
    last=post[:,1:,:].reshape(-1,3)
    a,b,c,e=map(softmax,[pre,last,blank,blank0])
    origin,oldans,q,q0=[v.argmax(1)for v in [a,b,c,e]]
    no=np.full(4*n,-1,dtype=int)
    assert vals.shape==(n*4,4)
    def output(name,res,branches,src=None,addr=None,empty=None):
        h=q[::4]if empty is None else empty
        act=np.c_[h,res.reshape(n,4)]
        reads=addr>=0 if addr is not None else src
        return name,act,branches,addr,reads
    yield output('post',oldans,1)
    yield output('fallback',q,1,no>=0)
    yield output('before',origin,1,empty=q0[::4])
    yield output('before_board',origin,1,no<0)
    yield output('blend_two', (a+c).argmax(1),2)
    yield output('blend_readers',(a+b).argmax(1),2)
    yield output('interpolate_post',(b+c).argmax(1),2)
    yield output('contrast_post',(2*last-blank).argmax(1),2)
    yield output('shift',(pre-blank0+blank).argmax(1),3)
    for tag,cond,k in [('confidence',a.max(1)>c.max(1),2),('ablate',origin!=q0,3),
                       ('prob_change',abs(a-e).sum(1)>1,3)]:
        yield output(tag,np.where(cond,origin,q),k,cond)
    for kind in names:
        p=softmax(z[kind]);m=mats[kind]
        d=m.shape[1]
        if kind=='cycle':
            u=np.take_along_axis(p,(np.arange(3)[None,None,:]+np.arange(3)[None,:,None])%3,2).mean(1)
            accept=u.max(-1)>2/3
            yield output('cycle',np.where(accept,u.argmax(-1),q),4,accept)
        elif kind=='constant':
            h=np.arange(3)
            v=p[:,h,h].mean(1)>2/3
            yield output('uniform_test',np.where(v,origin,q),5,v)
        else:
            for hard in (False,True):
                j,val=decode(m,p,hard=hard)
                send=np.where(j<0,q,vals[np.arange(len(j)),j])
                yield output(kind+('_hard'if hard else ''),send,d+1,addr=j)
                if kind=='code9'and not hard:
                    jj=np.where(j<0,-1,(j+1)%4)
                    yield output('wrong_slot',np.where(jj<0,q,vals[np.arange(len(j)),jj]),d+1,addr=jj)
    # No pair grouping is used for decisions. All operations up to the reshape above act row-by-row.
def assess(old,post,gold,vals,mats,z):
    n=len(old)
    # Verify true positive location solely for diagnostics and oracle baselines.
    v=vals.reshape(n,4,4)
    pos=(v[:,0]!=v[:,1])
    assert np.all(pos.sum(-1)==1) and np.array_equal(v[:,1],v[:,3])
    j=pos.argmax(-1)
    assert np.array_equal(gold[:,1],v[np.arange(n),0,j])and np.array_equal(gold[:,2],v[np.arange(n),1,j])
    empty=np.full(n,-1)
    true=np.stack([j,j,empty,empty],axis=1)
    fallback=post[:,0].argmax(1)
    ideal=np.broadcast_to(fallback[:,None],(n,5)).copy()
    ideal[:,1:3]=gold[:,1:3]
    strategies=list(decisions(old,post,vals,mats,z))
    strategies.extend([('address_oracle',ideal,1,true.ravel(),(true>=0).ravel()),('both_oracle',gold.copy(),0,true.ravel(),(true>=0).ravel())])
    for name,act,reads,addr,use in strategies:
        assert act.shape==gold.shape and act.min()>=0 and act.max()<3
        for guard in ('raw','protect'):
            x=act.copy()
            if guard=='protect':x[:,4]=fallback
            m=indicators(np.eye(3)[x],gold)
            # Also log action changes conditional on absence / presence, independent of correct fallback.
            d=dict(method=name,guard=guard,passes=reads,**{k:float(v.mean())for k,v in m.items()},
                   use_live='',use_other='',use_review='',locate='',strict_scope='')
            if use is not None:
                v1=use.reshape(n,4).copy()
                if guard=='protect':v1[:,3]=False
                d.update(use_live=float(v1[:,:2].mean()),use_other=float(v1[:,2].mean()),use_review=float(v1[:,3].mean()))
            if addr is not None:
                u=addr.reshape(n,4).copy()
                if guard=='protect':u[:,3]=-1
                d.update(locate=float((u[:,:2]==true[:,:2]).mean()),strict_scope=float((u==true).all(1).mean()))
            yield d,m,x
def main(model='olmo1'):
    out=[];cost=[];pairs=[];eg=[];allm={}
    dest=DEST/('address_'+model)
    dest.mkdir(exist_ok=True)
    for ds in DSETS:
        for seed in SEEDS:
            a=find(ds,model,seed,prefix='address')
            c=load(a/'complete.json')
            warm=find(ds,model,seed)
            assert c['parent_sha']==sha(warm/'complete.json')
            for k,v in c['cost'].items():
                cost.append(dict(dataset=ds,seed=seed,kind=k,model=model,run=a.name,gpu=c['gpu'],total=c['total_s'],peak_mib=c['peak_mib'],**v))
            for side in COHORTS:
                source=a/(side+'.npz')
                assert sha(source)==c['file'][side]
                with np.load(source)as t:
                    vals=t['values'];mats={k:t['m_'+k]for k in names};z={k:t['z_'+k]for k in names}
                old,y,who=endpoint(warm,side)
                for tag,rep in RUNS:
                    post,b,ids=endpoint(find(ds,model,seed,tag,rep),side)
                    assert np.array_equal(y,b)and np.array_equal(ids,who)
                    key=dict(ds=ds,model=model,seed=seed,cohort=side,arm=tag+str(rep))
                    scores={};chosen={}
                    for row,m,act in assess(old,post,y,vals,mats,z):
                        out.append(dict(**key,**row))
                        if row['guard']=='raw':
                            scores[row['method']]=m
                            chosen[row['method']]=act
                    for rival in scores:
                        if rival=='code9':continue
                        d=dict(**key,rival=rival)
                        for k,v in scores['code9'].items():
                            h=scores[rival][k]
                            d[k]=float(v.mean()-h.mean())
                            d[k+'_win']=int((v&~h).sum());d[k+'_loss']=int((h&~v).sum())
                        pairs.append(d)
                    allm[key['arm']]=list(m)
                    if key['arm']=='other2':
                        np.savez_compressed(dest/f'outputs_{ds}_{seed}_{side}.npz',ids=ids,gold=y,**chosen)
                        a0,a1=scores['post']['all5'],scores['code9']['all5']
                        for q,l in [('gain',~a0&a1),('cost',a0&~a1),('fail',~a1)]:
                            ix=np.flatnonzero(l)
                            for i in ix[:3]:
                                fmt=lambda x:''.join(ACTIONS[j]for j in x[i])
                                eg.append(dict(**key,case=q,uid=ids[i],i=int(i),gold=fmt(y),before=fmt(chosen['before']),
                                          post=fmt(chosen['post']),code=fmt(chosen['code9'])))
    save(dest/'all.csv',out);save(dest/'paired.csv',pairs);save(dest/'costs.csv',cost);save(dest/'examples.csv',eg)
    keys=allm['other2']
    summary=list(grouped(out,['ds','model','cohort','arm','guard','method'],['passes']+keys))
    attrs=list(grouped([r for r in out if r['locate']!=''],['ds','model','cohort','arm','guard','method'],
                ['use_live','use_other','use_review','locate','strict_scope']))
    save(dest/'means.csv',summary);save(dest/'scope.csv',attrs)
    dif=list(grouped(pairs,['ds','model','cohort','arm','rival'],keys,True))
    save(dest/'diff.csv',dif)
    for ds in DSETS:
        print('dataset',ds,'old F R 5, new F R 5')
        for method in scores:
            r=[v for v in summary if v['ds']==ds and v['arm']=='other2'and v['guard']=='raw'and v['method']==method]
            assert len(r)==2
            print('%17s'%method,*[' '.join('%4.1f'%(s[k]*100)for k in ('F','R','all5')) for s in r[::-1]])
    print('OK',len(out),len(pairs))
if __name__=='__main__':main()

