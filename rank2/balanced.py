"""Fixed exposure in four-way menus, post-assessment development study."""
from pathlib import Path
import os,json,sys,itertools,math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from rank2.expansion import (aux_grades,winners,order,AUX,ROOT,DIR,PRIMARY,CLEAN,EXPOSED,DRAWS,SEED,
                             proof,random_control,token,save,sha)
from rank2.identity_aux import restrict,Extended,read_tables
from rank2.identity_assess import info
from rank2.expansion_check import validate,read,OUT

def menus(t,k=4):
    g=np.array(list(itertools.combinations(range(t),k)),dtype=int)
    assert len(g)==math.comb(t,k)
    return g

def incidence(t,g,degree):
    n,k=g.shape
    index={v:i for i,v in enumerate(itertools.combinations(range(t),degree))}
    rows=np.array([[index[s] for s in itertools.combinations(row,degree)] for row in g])
    mass=math.comb(k,degree)/math.comb(t,degree)
    return csc_matrix((np.ones(rows.size),(rows.ravel(),np.repeat(np.arange(n),rows.shape[1]))),
                       shape=(len(index),n)),np.full(len(index),mass)

def design(t,g,v,degrees=(1,2)):
    n,k=g.shape
    data={'uniform':np.full(n,1./n)};cert={}
    one,r=incidence(t,g,1)
    def add(key,mask):
        assert mask.any()
        data[key]=mask/mask.sum()
    if t%k==0:
        bins=g//(t//k)
        add('one_per_band',np.all(bins==np.arange(k),axis=1))
        add('blocks',g[:,-1]//k==g[:,0]//k)
        add('stride',np.all(g%(t//k)==g[:,0,None]%(t//k),axis=1))
    cycle={tuple(sorted((np.arange(k)+i)%t)) for i in range(t)}
    add('windows',np.array([tuple(x) in cycle for x in g]))
    for d in degrees:
        mat,target=incidence(t,g,d)
        for direction,sign in [('low',1),('high',-1)]:
            key=direction+str(d)
            result=linprog(sign*v,A_eq=mat,b_eq=target,bounds=(0,None),method='highs-ds')
            assert result.success,result.message
            x=result.x.copy()
            assert x.min()>=-1.e-8
            x[x<0]=0
            dual=result.eqlin.marginals
            residual=float(np.max(abs(mat@x-target)))
            gap=float(abs(x@v*sign-dual@target))
            defect=max(0.,float(np.max(mat.T@dual-sign*v)))
            assert max(residual,gap,defect)<1.e-7,(residual,gap,defect)
            data[key]=x
            cert[key]=dict(gap=gap,worst_dual_defect=defect,residual=residual,
              dual=dual.tolist(),probability=[[int(j),float(x[j])] for j in np.flatnonzero(x)])
    for x in data.values():
        assert np.min(x)>=0 and abs(sum(x)-1.)<1.e-7 and np.max(abs(one@x-r))<1.e-7
    return data,cert

def matrix(x,y,g):
    # Columns already in historical priority. Stable argmax avoids new ties.
    assert x.shape==y.shape
    n,t=x.shape
    rows=np.arange(n)[:,None]
    result=np.empty((n,len(g)));maximum=np.empty_like(result)
    for start in range(0,len(g),192):
        sl=slice(start,start+192)
        menu=g[sl]
        location=x[:,menu].argmax(2)
        system=menu[np.arange(len(menu)),location]
        result[:,sl]=y[rows,system]
        maximum[:,sl]=y[:,menu].max(2)
    return result,maximum

def panel(a,b,z,base):
    seq=order(a)
    n,t=b.y.shape
    assert sorted(seq)==list(range(20))
    j=z['choices']['Pair']
    g=menus(t)
    xa,xb=a.scores[:,:,j],b.scores[:,:,j]
    def values(x,d):
        y=d.y
        y4,oracle=matrix(x[:,seq],y[:,seq],g)
        full=y[np.arange(len(y)),seq[x[:,seq].argmax(1)]]
        simple=(random_control(seq,x)[0]*y).sum(1)
        assert np.allclose(y4.mean(1),simple) and np.array_equal(seq[x[:,seq].argmax(1)],winners(seq,x)[:,-1])
        return y4,oracle,full
    train,_,old=values(xa,a)
    test,oracle,full=values(xb,b)
    policies,cert=design(t,g,a.w@train)
    obs={};details={}
    for k,v in policies.items():
        payoff=test@v
        diff=full-payoff
        obs[k]=payoff;obs['gain_'+k]=diff
        details[k]=dict(nonzero=int((v>1.e-12).sum()),
            training_payoff=float(100*a.w@(train@v)),training_gain=float(100*a.w@(old-train@v)),
            opportunity=float(100*b.w@(b.y.max(1)-oracle@v)),
            damaged=float(100*b.w@((1-full)*payoff)),
            improved=float(100*b.w@(full*(1-payoff))))
    obs.update(all=full,hist4=test[:,0],gain_hist4=full-test[:,0])
    for left,right in [('one_per_band','blocks'),('stride','blocks'),('one_per_band','uniform'),
                       ('high1','low1'),('high2','low2'),('hist4','uniform')]:
        obs[left+'-'+right]=obs[left]-obs[right]
    result=base.view(b,b.w).reduce(100*np.column_stack(list(obs.values())))
    return dict(details=details,certificates=cert,order=seq.tolist(),judge=int(j)),list(obs),result.value,result.draw

def experiment():
    assert validate()==read(OUT)
    z=read(AUX)['panels']
    cases,systems,_=read_tables(aux_grades(),z)
    w=proof()
    origin=ROOT/'.bench/rank2'/w['job']/'components.json'
    assert sha(origin)==w['groups']
    base=Extended(np.array(read(origin)[1]),[b for a,b in cases.values()],DRAWS,SEED)
    reports={};all_rows={}
    for name,(a,b) in cases.items():
        log,labels,value,draw=panel(restrict(a,systems),restrict(b,systems),z[a.name],base)
        reports[name]=log;all_rows[name]=(labels,value,draw)
        print('panel',name,flush=True)
    def summarize(keys):
        names=all_rows[keys[0]][0]
        assert all(all_rows[k][0]==names for k in keys)
        value,draw=[np.mean([all_rows[k][i] for k in keys],axis=0) for i in (1,2)]
        return {k:info(x,y) for k,x,y in zip(names,value,draw.T)}
    for name in reports:reports[name]['statistics']=summarize([name])
    for name,z in read(DIR/'expansion_assessment.json')['panels'].items():
        for k,t in [('all','A'),('hist4','S'),('uniform','Random4')]:
            x=reports[name]['statistics'][k];y=z['statistics'][t]
            assert np.allclose(x['ci'],y['ci']) and abs(x['estimate']-y['estimate'])<1.e-8
    output=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),study=sha(OUT),seed=SEED,
          draws=DRAWS,panels=reports,summary={k:summarize(tasks) for k,tasks in
          [('five',PRIMARY),('three',CLEAN),('development',['livecodebench','mmlupro'])]})
    save(Path(os.environ['RANK_PRIVATE'])/'balanced.json',output)
    print('PASS',len(reports),len(labels))

def test():
    rng=np.random.default_rng(901)
    for t in (8,10,12):
        for k in (2,3,4):
            g=menus(t,k)
            x=rng.integers(0,6,(27,t));y=rng.random(x.shape)
            m,o=matrix(x,y,g)
            for j,row in enumerate(g):
                assert np.allclose(m[:,j],[b[max(row,key=lambda i:a[i])] for a,b in zip(x,y)])
                assert np.allclose(o[:,j],y[:,row].max(1))
            result,z=design(t,g,m.mean(0))
            for l in ('1','2'):
                assert m.mean(0)@result['low'+l]<=m.mean()+1.e-7
                assert m.mean(0)@result['high'+l]>=m.mean()-1.e-7
            if k==2:assert np.allclose(result['low2'],result['uniform'])
    print('PASS fixed-marginal and pairwise incidence tests')
if __name__=='__main__':{'test':test,'run':experiment}[sys.argv[1]]()
