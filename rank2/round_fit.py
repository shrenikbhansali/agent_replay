"""Crossed action tests on exact round-robin schedules. Score each answer once."""
from itertools import combinations
from pathlib import Path
import sys,os,json
import numpy as np
from rank2.expansion import (order,token,ROOT,DIR,save,sha,aux_grades,SEED,DRAWS,proof,PRIMARY,CLEAN,
                             EXPOSED,AUX,random_control)
from rank2.identity_assess import info
from rank2.mt_eval import top,choose,Calibrator
from rank2.identity_aux import Extended,read_tables,restrict
from rank2.menu import offsets
from rank2 import rounds

Q=4
N=Q*Q
PER=Q*(Q+1)
ROUND_SEED=2026123191

def payoff(y,z,g):
    """y[question,system], z[question,system,judge]. Columns in historical order."""
    n,t,j=z.shape
    assert (n,t)==y.shape and (np.diff(g,axis=1)>0).all()
    out=np.empty((n,j,len(g)),dtype=np.float32)
    oracle=np.empty((n,len(g)),dtype=np.float32)
    for start in range(0,len(g),96):
        sl=slice(start,start+96)
        sets=g[sl]
        for l in range(j):
            x=z[:,:,l][:,sets]
            u=x.argmax(2)
            out[:,l,sl]=y[np.arange(n)[:,None],sets[np.arange(len(sets)),u]]
        oracle[:,sl]=y[:,sets].max(2)
    prior=y[:,g[:,0]]
    assert np.all(out<=oracle[:,None,:]+1.e-6)
    return out,oracle,prior

def historical_fields(x,y,w):
    agree=[];threshold=[]
    for j in range(x.shape[2]):
        v,eps=Calibrator(x[:,:,j],y).optimize(w[None])
        agree.append(float(v[0]));threshold.append(float(eps[0]))
    p=int(choose(np.array(agree)))
    full=w@((top(x)*y[:,:,None]).sum(1))
    return p,dict(P=p,F=int(choose(full)),agreement=agree,full=full.tolist(),threshold=threshold)

def certify(g,idx):
    """Check both primitive blocks and every pair incidence for each entire schedule."""
    r=g[idx].reshape(Q+1,Q,Q)
    assert rounds.validate(r)
    inc=np.zeros((N,N),int)
    for block in g[idx]:
        inc[np.ix_(block,block)]+=1
    assert np.array_equal(inc,np.ones((N,N),int)+Q*np.eye(N,dtype=int))
    return True

def optimize(v,prior,p,seed,starts=12,steps=30):
    """v[menu,judge] and prior[menu] are historical only."""
    rng=np.random.default_rng(seed+1)
    g=rounds.menus(Q)
    def idx(s):
        x=rounds.indices(s).reshape(-1)
        assert certify(g,x)
        return x
    design={'historical':idx(rounds.rounds(Q))}
    rand=np.stack([idx(rounds.rounds(Q,rng.permutation(N))) for _ in range(512)])
    design['random_a']=rand[0];design['random_b']=rand[1]
    criteria={'p':v[:,p],'inc':v[:,p]-prior}
    paired=list(combinations(range(v.shape[1]),2))
    for j,l in paired:criteria[f'{j}v{l}']=v[:,j]-v[:,l]
    for key,col in criteria.items():
        z=rounds.optimize(Q,col,seed,nstarts=starts,steps=steps)
        for h in ('high','low'):design[key+'_'+h]=idx(z[h])
    hist={name:v[m].mean(0) for name,m in design.items()}
    selected={name:int(choose(x)) for name,x in hist.items()}
    def quality(pair):
        j,l=pair
        key=f'{j}v{l}'
        a,b=hist[key+'_high'],hist[key+'_low']
        u=a[j]-a[l];r=b[l]-b[j]
        return (min(u,r),u+r)
    j,l=max(paired,key=quality)
    def loss(pair):
        a,b=pair;u=selected[a];r=selected[b]
        x=hist[a][u]-hist[a][r];y=hist[b][r]-hist[b][u]
        return (min(x,y),x+y)
    a,b=max(combinations(design,2),key=loss)
    matched=dict(names=[a,b],judges=[selected[a],selected[b]],objective=list(loss((a,b))))
    return design,rand,dict(schedule={k:d.tolist() for k,d in design.items()},random_hash=token(rand),
              history={k:v.tolist() for k,v in hist.items()},select=selected,match=matched,
              reversal=dict(judges=[j,l],objective=list(quality((j,l)))),
              seed=seed,steps=steps,starts=starts)

def build(y,x,w,seq,seed=ROUND_SEED,starts=12,steps=30):
    g=rounds.menus(Q)
    p,s=historical_fields(x,y,w)
    result,_,base=payoff(y,x,g)
    v=np.einsum('i,ijk->kj',w,result)
    prior=w@base
    u=int(choose(v.mean(0)))
    designs,rand,record=optimize(v,prior,p,seed,starts,steps)
    return dict(field=s,uniform=u,sequence=seq.tolist(),**record),designs,rand

def fixed(bx,rec,designs,seq):
    g=rounds.menus(Q)
    return {name:token(np.stack([seq[g[ids][np.arange(PER),bx[:,:,j][:,g[ids]].argmax(2)]]
                      for j in range(bx.shape[2])])) for name,ids in designs.items()}

def test_values(y,x,w,rec,designs,rand,offset):
    g=rounds.menus(Q)
    p=rec['field']['P'];u=rec['uniform'];f=rec['field']['F']
    raw,oracle,prior=payoff(y,x,g)
    corrected=payoff(y,offset[:,:,None],g)[0][:,0]
    n,t,j=x.shape
    assert t==N
    mean=lambda mat,idx:mat[...,idx].mean(-1,dtype=float)
    bank={name:mean(raw,idx) for name,idx in designs.items()}
    def levels(name):
        idx=designs[name]
        v=bank[name][:,p];h=mean(prior,idx)
        return dict(P=v,U=bank[name][:,u],F=bank[name][:,f],H=h,O=mean(corrected,idx),
                    chosen=bank[name][:,rec['select'][name]],increment=v-h,oracle=mean(oracle,idx))
    z={};details={}
    obs=lambda k,v:z.update({k:v})
    for key in ['p','inc']:
        r=levels(key+'_high');s=levels(key+'_low')
        for k in r:
            obs(key+'_high/'+k,r[k]);obs(key+'_low/'+k,s[k]);obs(key+'/gap_'+k,r[k]-s[k])
    un=raw.mean(2,dtype=float)
    uniform,forced=random_control(np.arange(N),x[:,:,p])
    assert np.allclose((uniform*y).sum(1),un[:,p])
    full=y[np.arange(n),x[:,:,p].argmax(1)]
    for k,v in [('full',full),('uniform',un[:,p]),('uniform_U',un[:,u]),('uniform_H',prior.mean(1)),
                ('uniform_O',corrected.mean(1,dtype=float)),('uniform_oracle',oracle.mean(1,dtype=float))]:
        obs(k,v)
    for k in ('uniform','p_high/P','p_low/P'):obs('full-'+k,full-z[k])
    raw_mu=np.einsum('i,ijm->mj',w,raw)
    random=raw_mu[rand,p].mean(1)
    differences=abs(random[::2]-random[1::2])
    details['random']=dict(n=len(random),mean=float(100*random.mean()),
              sd=float(100*random.std(ddof=1)),mean_abs=float(100*differences.mean()),
              quantiles=(100*np.quantile(differences,[.5,.9,.95,.99])).tolist())
    obs('random_a-b',bank['random_a'][:,p]-bank['random_b'][:,p])
    r,s=rec['reversal']['judges'];key=f'{r}v{s}'
    va,vb=bank[key+'_high'],bank[key+'_low']
    m0,m1=va[:,r]-va[:,s],vb[:,s]-vb[:,r]
    obs('rev_a',m0);obs('rev_b',m1);obs('rev_swing',m0+m1)
    a,b=rec['match']['names'];i,j=rec['match']['judges']
    for k,name,left,right in [('a',a,i,j),('b',b,j,i)]:
        v=bank[name];post=w@v
        details[k]=dict(payoffs=(100*post).tolist(),best=int(choose(post)))
        obs('loss_'+k,v[:,left]-v[:,right])
    ma,mb=bank[a],bank[b]
    matched=(ma[:,i]+mb[:,j])/2
    crossed=(ma[:,j]+mb[:,i])/2
    baseline=(ma+mb)/2
    best=(ma[:,details['a']['best']]+mb[:,details['b']['best']])/2
    obs('matched',matched)
    for k,alt in [('crossed',crossed),('P',baseline[:,p]),('F',baseline[:,f]),('uniform',baseline[:,u]),
              ('prior',(mean(prior,designs[a])+mean(prior,designs[b]))/2),
              ('O',(mean(corrected,designs[a])+mean(corrected,designs[b]))/2)]:
        obs('compare/'+k,alt);obs('match-'+k,matched-alt)
        details['regret_'+k]=float(100*w@(best-alt))
    details['matched_regret']=float(100*w@(best-matched))
    assert np.allclose(z['match-crossed'],(z['loss_a']+z['loss_b'])/2)
    details['reversal']=bool(w@m0>1.e-10 and w@m1>1.e-10)
    details['changed']=bool(i!=j)
    details['positive_both']=bool(w@z['loss_a']>1.e-10 and w@z['loss_b']>1.e-10)
    details['best_differs']=bool(details['a']['best']!=details['b']['best'])
    return z,details

def panel(a,b,base):
    seq=order(a)[:N];x=a.scores[:,seq];y=a.y[:,seq]
    h,designs,rand=build(y,x,a.w,seq)
    bx=b.scores[:,seq]
    actions=fixed(bx,h,designs,seq)
    j=h['field']['P']
    offset,_=offsets(x[:,:,j],bx[:,:,j],y,a.w)
    values,details=test_values(b.y[:,seq],bx,b.w,h,designs,rand,offset)
    numerics=base.view(b,b.w).reduce(100*np.column_stack(list(values.values())))
    return dict(history=h,details=details,actions=actions),list(values),numerics.value,numerics.draw

def run():
    from rank2.expansion_check import read,validate,OUT
    assert validate()==read(OUT)
    z=read(AUX)['panels']
    cases,systems,_=read_tables(aux_grades(),z)
    w=proof()
    origin=ROOT/'.bench/rank2'/w['job']/'components.json'
    assert sha(origin)==w['groups']
    base=Extended(np.array(read(origin)[1]),[b for a,b in cases.values()],DRAWS,SEED)
    reports={};all_rows={}
    for name,(a,b) in cases.items():
        log,labels,value,draw=panel(restrict(a,systems),restrict(b,systems),base)
        reports[name]=log;all_rows[name]=(labels,value,draw)
        print('panel',name,flush=True)
    def summarize(keys):
        names=all_rows[keys[0]][0]
        assert all(all_rows[k][0]==names for k in keys)
        value,draw=[np.mean([all_rows[k][i] for k in keys],axis=0) for i in (1,2)]
        return {k:info(x,y) for k,x,y in zip(names,value,draw.T)}
    for name in reports:reports[name]['statistics']=summarize([name])
    output=dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),planner=sha(Path(rounds.__file__)),
          study=sha(OUT),seed=SEED,draws=DRAWS,panels=reports,summary={k:summarize(tasks) for k,tasks in
          [('five',PRIMARY),('three',CLEAN),('development',['livecodebench','mmlupro'])]})
    save(Path(os.environ['RANK_PRIVATE'])/'round_fit.json',output)
    print('PASS',len(reports),len(labels))

def test():
    rng=np.random.default_rng(7113)
    g=rounds.menus(4)
    x=rng.integers(0,6,(83,16,4)).astype(float)
    y=rng.integers(0,2,(83,16)).astype(float)
    wt=lambda n:np.ones(n)/n
    seq=rng.permutation(N)
    v,o,h=payoff(y,x,g)
    for i in [0,33,61]:
        for j in range(4):
            assert np.array_equal(v[i,j],[y[i,max(row,key=lambda u:x[i,u,j])] for row in g])
    a,d,r=build(y[:60],x[:60],wt(60),seq,starts=2,steps=3)
    assert len(fixed(x[60:],a,d,seq))==len(d)
    z,meta=test_values(y[60:],x[60:],wt(23),a,d,r,x[60:,:,0])
    assert np.allclose(z['p/gap_increment'],z['p/gap_P']-z['p/gap_H'])
    json.dumps([a,meta])
    print('PASS synthetic',len(z),len(d))
if __name__=='__main__':{'test':test,'run':run}[sys.argv[1]]()
