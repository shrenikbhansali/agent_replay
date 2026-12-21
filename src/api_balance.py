"""Paired memory interventions with matched address marginals at each observed task."""
import sys,numpy as np
from api_held import get,agent
from api_replay import proof
from api_data import OUT,read,fn
from api_plan import planfile
from api_report import paired,save
from api_factor import sensitivity
from api_law import compact
X=np.array([0,1,0,1])
Y=np.array([0,0,1,1])
MODES=('none','random','fill','reinforce','pagecache','unbounded')
def compose(q,alpha,policy,seen):
    h=(1+alpha*(Y-X))/2
    # Table columns are correctness, input token count, output token count.
    def supplied(x,y):
        f=q[0,x];g=q[1,y]
        return np.column_stack((f[:,0]*g[:,0],f[:,1:]+g[:,1:]))
    if policy=='none':return supplied(X,Y),np.zeros(4)
    if policy=='pagecache':
        return h[:,None]*supplied(X|int(seen[0]),Y)+(1-h[:,None])*supplied(X,Y|int(seen[1])),h
    if policy=='unbounded':
        return supplied(X|int(seen[0]),Y|int(seen[1])),np.zeros(4)
    return h[:,None]*supplied(X+2,Y)+(1-h[:,None])*supplied(X,Y+2),h
def measures(table,pr,seen):
    q=np.asarray(table,float)
    a,b=pr[:2]
    delta=a[3]-b[3]
    out={}
    pref={}
    costres=[]
    for pol,alpha in [('none',0),('random',0),('fill',1),('reinforce',-1),('pagecache',1),('unbounded',0)]:
        mat,h=compose(q,alpha,pol,seen)
        assert np.isclose(a@h,b@h,atol=1.e-9)
        gap=(a-b)@mat
        # Each page and each retrieval has an additive input token cost (the tokenizer boundary matters).
        # An archived signature substitutes for a paid page. Only demonstration reads concatenate.
        if pol!='pagecache':costres.append(abs(gap[1]))
        pref[pol]=gap[0]
        out.update({pol+'_together':a@mat[:,0],pol+'_apart':b@mat[:,0],pol+'_gap':gap[0],
            pol+'_input':a@mat[:,1],pol+'_inputs_gap':gap[1],pol+'_gen':a@mat[:,2],pol+'_gen_gap':gap[2],
            pol+'_uniform':pr[2]@mat[:,0],pol+'_first':pr[3]@mat[:,0],pol+'_next':pr[4]@mat[:,0]})
    (n,d,r,s),(u,f,k,g)=q[:,:,0]
    assert abs(pref['none']-delta*(d-n)*(f-u))<1e-8
    assert abs(pref['fill']-delta*((r*u+n*k+s*f+d*g)/2-d*k-r*f))<1e-8
    assert abs(pref['random']-delta*((s-r)*(f-u)+(d-n)*(g-k))/2)<1e-8
    assert abs(pref['fill']+pref['reinforce']-2*pref['random'])<1e-8
    out.update(net=pref['fill']-pref['none'],address=pref['fill']-pref['random'],
              delta=delta,costres=max(costres),
              together_gain=out['fill_together']-out['random_together'],
              apart_gain=out['fill_apart']-out['random_apart'])
    return out
def test():
    rng=np.random.default_rng(270)
    count=0
    for h in range(8):
        order=[list(range(8)),[1,2,0,3,4,5,6,7]]
        pr=compact(order,h,1,2)
        for k in range(256):
            bits=np.array([(k>>i)&1 for i in range(8)]).reshape(2,4)
            lens=np.array([[2,5,7,10],[4,7,11,14]])
            x=np.stack([bits,lens,2*lens+bits],axis=-1)
            out=measures(x,pr,[True,False])
            assert out['costres']<1e-9
            count+=1
    print('checked',count,flush=True)
def records(label,t,split='dev',guide='olmo7'):
    code=agent(label)
    values=get(code,t,split,guide)['observations']
    plan=read(planfile(split))['plan']
    data=read(fn(split,'tasks'));y=read(fn(split,'y'))
    source=read(fn('train','tasks'))
    archived={source[u]['name']for u in list(source)[:691*(t+1)]}
    group=[]
    for u,r in values.items():
        hit=data[u]['tools'].index(y[u]['first'])
        z=compact(plan[u]['orders'][guide],hit,*r['index'])
        obs=measures(r['calls'],z,[k in archived for k in r['names']])
        group.append(dict(uid=u,group=r['group'],held=r['held'],reused=r['reused'],**obs))
    return group
def report(sample,methods,subset):
    groups=[r['group']for r in sample[methods[0]]]
    cols=list(sample[methods[0]][0])[4:]
    arrays={}
    for method in methods:
        rs=sample[method]
        assert [x['group']for x in rs]==groups
        assert [x['uid']for x in rs]==[x['uid']for x in sample[methods[0]]]
        arrays[method]=np.array([[r[k]for k in cols]for r in rs])
    for m in ('1','7'):
        for a,b in [('pair','visible'),('pair','mix'),('blind','visible'),('target','pair'),('mix','visible')]:
            one,two=[m+'-'+s for s in (a,b)]
            if one in arrays and two in arrays:arrays[m+'-'+a+'_minus_'+b]=arrays[one]-arrays[two]
    rows=[]
    for label,x in arrays.items():
        avg=x.mean(0);l,h=paired(x,groups,4000)
        sl,sh=sensitivity(x,groups)
        if subset=='all':
            print(label,*(round(avg[cols.index(k)],4)for k in ('none_gap','random_gap','fill_gap','net','address',
                   'fill_together','fill_apart','pagecache_together','pagecache_apart','apart_gain')),
                   'max token residual',round(abs(x[:,cols.index('costres')]).max(),6),flush=True)
        for i,k in enumerate(cols):
            rows.append(dict(label=label,subset=subset,n=len(x),metric=k,mean=avg[i],lo=l[i],hi=h[i],slo=sl[i],shi=sh[i]))
    return rows
def run(split,tag,t,methods):
    test()
    sample={m:records(m,t,split)for m in methods}
    summary=[]
    for s,fnc in [('all',lambda v:True),('held',lambda v:v['held']>0),('seen',lambda v:v['held']==0),('novel',lambda v:v['reused']==0)]:
        summary+=report({m:[v for v in rs if fnc(v)]for m,rs in sample.items()},methods,s)
    save(OUT/f'balance270_{split}_{tag}_s{t}.csv',summary)
    save(OUT/f'balance270_{split}_{tag}_s{t}_raw.csv',[dict(label=m,**r)for m,rs in sample.items()for r in rs])
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4:])
