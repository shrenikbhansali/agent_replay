"""416. Fixed grade audit of joint measurements and exact learning obligations."""
from measure416 import (np,ROOT,read,write,sha,inputs,path,panel,seeds,cases,menu,lookup,key_tag,COEF,
     NAMES,SETTINGS,DESIGNS,floor,records,variance,certificate,DEST,NS)
import csv,math,sys,itertools,collections
def csvfile(p,rows):
    with p.open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def load(s):
    z=read(path(s));assert z['inputs']==inputs(s)
    keys={};tables={}
    for k in seeds(s):
        source=cases(s,k)
        assert z['rows'][str(k)]==[[u,act,key_tag(key)]for u,act,key in source]
        tables[k]=source
        for u,act,key in source:keys[key_tag(key)]=key
    assert set(keys)==set(z['plans'])
    checks={}
    for label,key in keys.items():
        a=lookup(key)
        plan=z['plans'][label]
        if not a.k:assert not plan
        else:assert len(plan)==len(SETTINGS)*len(DESIGNS)*len(COEF)
        checks[label]=audit(a,plan)
    return tables,checks,keys
def audit(a,plan):
    result={};n=len(a.worlds);Y=a.worlds;m=a.k
    D=np.zeros(n)
    for mode,W in COEF.items():
        C=np.stack([W[j].sum(0)for j in a.groups])if m else np.zeros((0,W.shape[1]))
        F=Y@C
        assert np.array_equal(F,a.lift@W)
        for setting in SETTINGS:
            low=floor(a,setting)
            for alg in DESIGNS:
                key=mode+'_'+setting+'_'+alg
                if m:
                    z=plan[key];p=np.array(z['p']);B=np.array(z['B']);nu=np.array(z['nu'])
                    assert (p>=0).all()and min(p-low)>-1.e-9 and abs(1-p.sum())<1.e-9
                    assert np.all(nu>=0)and abs(1-nu.sum())<1.e-9
                    fixed=alg!='optimal'or abs(1-low.sum())<1.e-10
                    dual=certificate(Y,C,p if fixed else low,nu,fixed)
                    assert abs(z['lower']-dual)<1.e-8
                    assert z['upper']-dual<=1.e-5*(1+z['upper'])
                    b=records(a,p,setting)
                    base=Y[:,0];returned=Y@p
                    common=dict(submit=returned,incumbent=base,change=returned-base,
                          lost=base*(1-returned),gain=(1-base)*returned,depart=D+1-p[0],
                          weight=b[:,1:m+1].sum(1)+b[:,2*m+1:].sum(1),memory=b[:,m+1:].sum(1),
                          lower=D+dual,upper=D+z['upper'])
                    step={'zero':np.zeros_like(C),'half':(p[:,None]*C.sum(0)-C)*.5,'optimal':B}
                else:
                    common={v:D for v in ('submit','incumbent','change','lost','gain','depart','weight','memory','lower','upper')}
                    p=D[:0];step={v:C for v in ('zero','half','optimal')}
                for adj,R in step.items():
                    metrics=dict(common)
                    V=variance(Y,C,p,R)if m else F
                    # Direct enumeration of what is actually returned after a single bit.
                    v=p>0
                    out=(R[None,v,:]+Y[:,v,None]*C[None,v,:])/p[None,v,None]
                    assert np.allclose(np.einsum('wmd,m->wd',out,p[v]),F,atol=1.e-8,rtol=0)
                    assert np.allclose(np.einsum('wmd,m->wd',(out-F[:,None,:])**2,p[v]),V,atol=1.e-8,rtol=0)
                    if adj=='optimal':assert np.allclose(common['upper'],V.sum(1).max())
                    total=V.sum(1);inter=V[:,-1]*(4 if mode=='joint'else 1)
                    metrics.update(risk=total,worst=D+max(total),inter=inter,adverse=D+max(inter))
                    result[(mode,setting,alg,adj)]=metrics
    return result
def grade(s,tables,checks):
    marks={};out=[];diag=[]
    for k,T in tables.items():
        d=panel(s,k);z=read(d/'scores.json');marks[str(k)]=sha(d/'scores.json')
        for f in ['cases.csv','public.json','policy.json']:assert sha(d/f)==z['files'][f]
        with (d/'cases.csv').open()as f:rows=list(csv.DictReader(f))
        assert len(rows)==len(T)==1244
        seen=collections.Counter();freq=collections.Counter()
        for row,(u,act,key)in zip(rows,T):
            assert row['uid']==u
            y=np.array([int(row[name+'_set'])for name in NAMES])
            assert np.array_equal(y,[int(row[g])for g in act])
            a=lookup(key);tag=key_tag(key)
            [i]=np.flatnonzero((a.lift==y).all(axis=1)).tolist()
            freq[(tag,i)]+=1
            seen.update(dict(a=y[0],b=y[1],c=y[2],d=y[3],effect=int((y@COEF['primary'])[0]),valid=int(a.k>0),distinct=a.k,
               ambiguous=int(len(a.buckets)>0),same=int(a.k==1 and min(a.col)>=0),constant=int(not np.any(a.lift@COEF['primary'])),
               jointconstant=int(not np.any(a.lift@COEF['joint'])),single=int(np.count_nonzero((a.lift@COEF['primary'])[1:a.k+1])<=1)))
        diag.append(dict(seed=k,**{j:v/len(rows)for j,v in seen.items()}))
        for mode,setting,alg,adj in next(iter(checks.values())):
            label=(mode,setting,alg,adj)
            t=collections.Counter()
            for (tag,i),n in freq.items():
                t.update({l:x[i]*n for l,x in checks[tag][label].items()})
            out.append(dict(seed=k,mode=mode,setting=setting,design=alg,offset=adj,**{j:v/len(rows)for j,v in t.items()}))
    return marks,out,diag
def run(s):
    tables,checks,keys=load(s)
    h,vals,diag=grade(s,tables,checks);res=[]
    for m,l,g,b in itertools.product(COEF,SETTINGS,DESIGNS,['zero','half','optimal']):
        sub=[r for r in vals if (r['mode'],r['setting'],r['design'],r['offset'])==(m,l,g,b)]
        assert len(sub)==3
        mu={j:float(np.mean([r[j]for r in sub]))for j in list(sub[0])[5:]}
        assert abs(mu['change']-mu['gain']+mu['lost'])<1.e-9
        if l=='safe':assert mu['depart']<=.25+1.e-9
        if l=='free':assert mu['weight']==mu['memory']==0
        if b=='optimal':assert abs(mu['worst']-mu['upper'])<1.e-8
        row=dict(mode=m,setting=l,design=g,offset=b,**mu)
        for j in ('risk','worst','inter','adverse','upper','lower'):row[j+'_pp']=100*math.sqrt(mu[j]/1244)
        res.append(row)
        if b=='optimal'and g in ('focus','optimal','class'):
            print('measure',s,m,l,g,*[round(row[k],4)for k in ('submit','depart','risk_pp','worst_pp','inter_pp','adverse_pp')])
    for l in ('learning','safe'):
        for v in ('weight','memory'):
            assert np.ptp([r[v]for r in res if r['setting']==l])<1.e-10
    out=DEST/('summary_'+s);out.mkdir()
    csvfile(out/'means.csv',res);csvfile(out/'perseed.csv',vals);csvfile(out/'analysis.csv',diag)
    print('frozen',s,write(out/'complete.json',dict(inputs=h,public=sha(path(s)),source=sha(ROOT/'src'/'outcome416.py'),
        files={p.name:sha(p)for p in out.glob('*.csv')})))
if __name__=='__main__':run(sys.argv[1])
