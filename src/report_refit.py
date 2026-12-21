"""312. Pool identical sets of new requests across learners, bootstrap paired tool-set clusters."""
import sys,numpy as np,itertools
from collections import defaultdict
from factor307 import read,write,D,stats
def files(m,a,x,s):
    key=f'exact312_{m}_{a}_{x}'+(''if s==299 else str(s))
    return [read(D/f'{key}_{p}.csv')for p in ('cases','pairs','components')]
def main(m,a,group):
    discovery=group=='d'
    seeds=[299]if discovery else [307,317,327]
    labels={'P':'PP','U':'UP','L':'UL','V':'PL'}
    items={}
    ratio={};rows=[];ref=None;rr=None
    for s in seeds:
        for x in ('PUL'if discovery else 'PULV'):
            k=labels[x];c,b,orig=files(m,a,x,s)
            for cal in ['main','fixed']:
                vals=[z for z in c if z['calibration']==cal]
                pp=[z for z in b if z['calibration']==cal]
                rid=[(z['uid'],z['group'])for z in vals]
                ix={u:i for i,(u,_)in enumerate(rid)};n=len(ix)
                pos=np.array([ix[z['uid']]for z in pp])
                if ref is None:ref=rid;rr=[(z['uid'],z['i'],z['j'])for z in pp]
                assert ref==rid and rr==[(z['uid'],z['i'],z['j'])for z in pp]
                assert n==len(vals) and all(vals[i]['group']==z['group']for i,z in zip(pos,pp))
                q={(cal,k,j):np.array([float(z[j])for z in vals])for j in list(vals[0])[3:]}
                def add(col,v):q[cal,k,col]=v
                def get(col):return q[cal,k,col]
                add('neural_only',get('raw1')-get('raw0'))
                add('erasedModel',((get('raw1')>get('raw0'))&(get('s111')<get('s100'))).astype(float))
                add('newmodel',(get('raw1')>get('raw0')).astype(float))
                assert np.array_equal(get('direct')+get('rewrite'),get('total'))
                # Aggregate elementary contrasts within tasks first. Ratios below also report per-comparison results.
                t,w,r,before,fixed,after=np.array([[float(z[j])for j in ('neural','rule','record','before','fixed','after')]for z in pp]).T
                assert np.allclose(before+t,fixed)and np.allclose(fixed+w+r,after)
                z=t+w+r
                target=next(z0 for z0 in orig if z0['mode']=='combined'and z0['calibration']==cal)
                def count(v):return np.bincount(pos,weights=v,minlength=n)
                ncomp=count(np.ones(len(pos)))
                assert ncomp.min()>0
                for delta in [.01,.05,.10]:
                    tag=''if delta==.01 else '_'+str(int(delta*100))
                    up=t>delta;rev=up&(z<-delta)
                    for nm,v in [('up',up),('rev',rev),('flip',up&(fixed>delta)&(after<-delta)),
                            ('break',up&(before>delta)&(after<-delta)),('back',(t<-delta)&(z>delta))]:
                        add(nm+tag,count(v)/ncomp)
                    cu=count(up);cr=count(rev)
                    add('hasrev'+tag,(cr>0).astype(float))
                    add('hasup'+tag,(cu>0).astype(float))
                    ratio[s,cal,k,'givenUp'+tag]=np.stack([cr,cu])
                    ratio[s,cal,k,'givenUpTask'+tag]=np.stack([cr/np.maximum(1,cu),cu>0])
                    ratio[s,cal,k,'perRequestUp'+tag]=np.stack([cr/ncomp,cu/ncomp])
                for nm,v in [('disp',w+r),('program',w),('memory',r)]:
                    ratio[s,cal,k,nm]=np.stack([count(-t*v),count(t*t)])
                    assert np.isclose(float(target[nm]),-t@v/(t@t),atol=1.e-12)
                assert np.isclose(float(target['rev']),np.average(get('rev'),weights=ncomp))
                ratio[s,cal,k,'eraseRate']=np.stack([get('erased'),get('new')])
                items.setdefault(s,{}).update(q)
                rows.append(dict(s=s,cal=cal,k=k,n=n,count=len(pos),
                           raw=get('neural_only').mean(),direct=get('direct').mean(),rewrite=get('rewrite').mean(),total=get('total').mean(),
                           new=get('new').sum(),erased=get('erased').sum(),rev=get('rev').mean(),up=get('up').mean(),
                           cond=float(target['rev'])/float(target['up']),disp=float(target['disp'])))
    # Pair all contrasts by task and training seed. Bootstrap the same clusters for each.
    for s in seeds:
        q=items[s]
        for u,v in [('UP','UL'),('PP','UP')]+([]if discovery else [('PP','PL')]):
            for (cal,k,name),r in list(q.items()):
                if k==u:q[cal,u+'-'+v,name]=r-q[cal,v,name]
        assert list(items[s])==list(items[seeds[0]])
    name=list(items[seeds[0]])
    X=np.stack([list(items[s].values())for s in seeds],axis=1)
    y=[g for _,g in ref]
    lead=stats([(cal+'|'+k,metric)for cal,k,metric in name],X,y,312,8000)
    for r in lead:
        r['cal'],r['k']=r['metric'].split('|')
        r['metric']=r.pop('contrast')
    keys=[t[1:]for t in ratio if t[0]==seeds[0]]
    Q=np.stack([[ratio[(s,*key)]for s in seeds]for key in keys]).mean(1)
    g,ii=np.unique(y,return_inverse=True);ng=len(g)
    total=np.zeros((ng,len(keys),2))
    np.add.at(total,ii,Q.transpose(2,0,1))
    boot=np.random.default_rng(312).multinomial(ng,np.full(ng,1/ng),size=8000)
    num=boot@total[:,:,0];den=boot@total[:,:,1]
    loc=total.sum(0);bounds=[]
    for j,(cal,k,metric)in enumerate(keys):
        ok=den[:,j]>0.
        v=num[ok,j]/den[ok,j]
        v0=loc[j,0]/loc[j,1] if loc[j,1]>0 else np.nan
        lo,hi=np.quantile(v,[.025,.975])if len(v)else [np.nan]*2
        bounds.append(dict(cal=cal,k=k,metric=metric,estimate=v0,low=lo,high=hi,
             numerator=loc[j,0],denominator=loc[j,1],valid=int(ok.sum())))
    tag=f'ans312_{m}_{a}_{group}'
    for suffix,data in [('cases',lead),('conditional',bounds),('seeds',rows)]:write(D/f'{tag}_{suffix}.csv',data)
    for k in ('PP','UP','UL','PL'):
        info={r['metric']:r['avg']for r in lead if r['cal']=='main'and r['k']==k}
        if not info:continue
        adj=[{r['metric']:r['estimate']for r in bounds if r['cal']==c and r['k']==k}for c in ['main','fixed']]
        print(tag,k,*[round(info[j]*100,3)for j in ('neural_only','direct','rewrite','total','rev','break')],
            *[round(v[j],4)for v in adj for j in ('givenUp','disp','program','memory')],flush=True)
    print('validated',tag,len(lead),len(bounds),len(rows),flush=True)
if __name__=='__main__':
    for m,a,t in itertools.product(*sys.argv[1:]):main(m,a,t)
