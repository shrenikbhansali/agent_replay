"""Construct all 37-by-50 forecasts from the 100 bank records. No assessment data."""
import sqlite3,os,sys,csv,math
import kernel897 as src
from kernel897 import ROOT,Path,hx,sha,put,load,plan,H,np,feature
OUT=ROOT/'results/program/898'
NAMES=['mean','list','example','interaction']
def report(p,rows):
    assert rows
    with p.open('x')as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return sha(p)
def score(G,L,ds):
    # G contains dot products of four unscaled answer-loss gradients per item.
    masks=feature(G);Z=L@H.T
    items=ds['items'];weight=np.array([z['weight']for z in items])
    tokens=np.array([z['tokens']for z in items])
    assert len(items)==100 and min(weight)>0 and min(tokens)>0
    between=np.asarray(ds['between'])
    assert between.shape==(37,50)
    metrics=np.zeros((4,2,37,50))
    for d,M in enumerate(masks):
        assert M.shape==(100,100)
        u=M[:74]*(4*weight[:74,None]) / tokens[None,:]
        a=u.reshape(37,2,50,2).sum((1,3))/2
        b=a.copy()
        j=np.arange(37)
        b[j,j]=u[2*j,2*j+1]+u[2*j+1,2*j]
        metrics[d]=a,b
        # Independent direct expression for both versions.
        for i in range(37):
            for k in range(50):
                for omit in [False,True]:
                    ref=sum(4*weight[q]*np.mean([M[q,r]/tokens[r]for r in (2*k,2*k+1)if not omit or q!=r])
                            for q in (2*i,2*i+1))
                    assert abs(ref-metrics[d,int(omit),i,k])<=1e-9*(1+abs(ref))
    out=[]
    for i in range(37):
        l=2*i;r=l+1
        a,b=items[l],items[r]
        assert a['api']==b['api']==i and a['release']==b['release']<4
        row=dict(api=i,key=ds['order'][i],release=a['release'],age=4-a['release'],length=(tokens[l]+tokens[r])/2,
                 visits=a['occurrences']+b['occurrences'],jaccard=a['within'],hits=(a['hits']+b['hits'])/4,
                 nll=(Z[l,0]/tokens[l]+Z[r,0]/tokens[r])/2,change=(abs(Z[l,3])/tokens[l]+abs(Z[r,3])/tokens[r])/2)
        for name,M,ab in zip(NAMES,masks,metrics,strict=True):
            t=np.sqrt(np.maximum(0,[M[l,l],M[r,r]]))
            den=np.prod(t)
            prod=M[l,r]
            cos=prod/den if den>0 else 0.
            assert abs(cos)<=1.+1.e-7
            row.update({name+'_'+k:f for k,f in dict(cos=cos,dot=prod,avg=t.mean(),geom=math.sqrt(den),
                                     full=ab[0,i,i],cross=ab[1,i,i]).items()})
        assert all(np.isfinite(float(x))for k,x in row.items()if k!='key')
        out.append(row)
    rows=[]
    for i in range(37):
        for j in range(50):
            v=dict(src=i,target=j,same=float(items[2*i]['release']==items[2*j]['release']),text=between[i,j])
            for d,name in enumerate(NAMES):
                v[name]=metrics[d,0,i,j]
                v[name+'_cross']=metrics[d,1,i,j]
                assert i==j or v[name]==v[name+'_cross']
            rows.append(v)
    return out,rows
def inputs(m):
    z,G,L,ref=src.access(m)
    ds,doc=plan.contract(m)
    assert z['pins']['proof']==doc
    return G,L,ds['manifest'],dict(kernel=ref,manifest=doc,files={str(p.resolve().relative_to(ROOT)):sha(p)for p in [Path(__file__),Path(src.__file__)]})
def access(m):
    q=OUT/m;r=load(q/'checked.json')
    assert r['pins']==inputs(m)[3]
    result=[]
    for k in ('scores','forecasts'):
        p=q/(k+'.csv');assert r[k]==sha(p)
        with p.open()as f:result.append(list(csv.DictReader(f)))
    return *result,sha(q/'checked.json')
def synthetic():
    rng=np.random.default_rng(6891);v=rng.normal(size=(100,4,6))
    for i in range(37):v[2*i+1,3]=v[2*i,3]*(-1)**i
    g=np.einsum('xa,bap->bxp',4*H.T,v).reshape(400,6)
    z=g@g.T
    M=feature(z)
    for unit,j in enumerate(M):assert np.allclose(j,v[:,unit]@v[:,unit].T)
    info=dict(items=[dict(api=i//2,release=1+(i>=74)*3,tokens=i+1,occurrences=4,
           weight=(i%6+1)/100.,within=.3,hits=i%3)for i in range(100)],order=list(range(50)),between=np.zeros((37,50)).tolist())
    a,b=score(z,np.zeros((100,4)),info)
    for i,r in enumerate(a):
        assert abs(r['interaction_cos']-(-1)**i)<1e-8
        assert r['interaction_cross']*(-1)**i>0
    assert len(b)==1850
    print('signed planted case passed',flush=True)
def main(m):
    synthetic()
    if m=='test':return
    G,L,ds,s=inputs(m);scores,forecast=score(G,L,ds)
    assert s==inputs(m)[3]
    d=OUT/m;d.mkdir(exist_ok=False,parents=True)
    r=dict(job=os.environ['SLURM_JOB_ID'],pins=s,scores=report(d/'scores.csv',scores),
           forecasts=report(d/'forecasts.csv',forecast))
    print('sealed',put(d/'checked.json',r))
    assert len(access(m)[0])==37
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
