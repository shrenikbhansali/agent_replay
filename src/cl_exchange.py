"""Estimate the influence of the assignment-average logits and remaining response on actual choices."""
from cl_recovery import *
from cl_recovery_report import verify,find_path,labels
from cl_delta_report import save,grouped,DEST
from cl_calendar import seq,ORDERS
import sys
LIVE=3
def clipdata(z,info):
    keys=info['mapping'][:LIVE*H]
    slots=z['code'][keys].astype(np.float64)
    grid=np.concatenate([z['control'][:,1:4].reshape(LIVE*H,1,3),z['rotation'][:LIVE*H]],axis=1)
    values=(info['values'][:LIVE*H,None]+np.arange(3)[None,:,None])%3
    return center(slots),center(grid.astype(np.float64)),values
def fits(z,info,y,true,keep,fields):
    probes,direct,val=clipdata(z,info)
    rows=[]
    for k,des in [('code9',probes[:,3:]),('code3',probes[:,:3])]:
        b=des.mean(1,keepdims=True)
        weight=estimate(k,des)
        slot=weight.reshape(H,LIVE,4)[:,1].argmax(-1)
        response=((np.eye(3)[val]-1/3)*weight[:,None,:,None]).sum(2)
        prediction=b+response
        test=~np.all(val[:,:,None,:]==DESIGN[k][None,None,:,:],axis=-1).any(2)
        hit=prediction.argmax(-1)==direct.argmax(-1)
        prior=b.argmax(-1)==direct.argmax(-1)
        residual=((direct-prediction)**2).sum(-1)
        baseline=((direct-b)**2).sum(-1)
        for mask,setting in [(test,'unseen'),(np.ones_like(test),'all')]:
            valid=mask&np.repeat(keep,LIVE)[:,None]
            assert valid.any() and baseline[valid].sum()>1.e-14
            for scope,part in [('live',valid),('actual',valid & (np.arange(3)==0)[None,:])]:
                rows.append(dict(**fields,table=k,scope=scope,assignment=setting,n=int(part.sum()),accuracy=hit[part].mean(),
                    prior=prior[part].mean(),sse=float(residual[part].sum()),total_energy=float(baseline[part].sum()),
                    explained=1.-residual[part].sum()/baseline[part].sum(),key=float((true[keep]==slot[keep]).mean())))
    return rows
def parts(z,info,mode):
    C,G,val=clipdata(z,info)
    b=(C[:,3:]if mode.startswith('nine')else C[:,:3]if mode=='three'else G).mean(1)
    x=G[:,0]
    if mode=='nine_rms':
        scale=np.sqrt(np.mean(C[:,3:]**2,axis=(1,2)))[:,None]
        assert np.all(scale>0.)
        b=b/scale;x=x/scale
    return b.reshape(H,LIVE,3),(x-b).reshape(H,LIVE,3)
def decomposition(u,v,info,y,keep,mode):
    bu,ru=parts(u,info,mode);bv,rv=parts(v,info,mode)
    if mode!='cycle':
        assert np.array_equal(bu[:,0],bu[:,1]) and np.array_equal(bv[:,0],bv[:,1])
    def measure(panel):
        t=u['control'].astype(np.float64)
        t[:,1:4]=panel
        return indicators(t,y)
    a,b,c,d=[measure(z)for z in (bu+ru,bv+ru,bu+rv,bv+rv)]
    head=indicators(u['control'],y)
    endpoint=indicators(v['control'],y)
    # Stored FP32 near-equalities are rare. Count them before forcing exact native tie conventions.
    flips={}
    for name,own,current,raw in [('U',a,u,bu+ru),('V',d,v,bv+rv)]:
        xs=current['control'][:,1:4]
        bad=raw.argmax(-1)!=xs.argmax(-1)
        equal=np.sort(xs,axis=-1)
        assert np.all(equal[...,1][bad]==equal[...,2][bad])
        flips[name]=int(bad.sum())
    a=head
    ref=u['control'].copy();ref[:,1:4]=v['control'][:,1:4]
    d=indicators(ref,y)
    output=[]
    for outcome in ('F','stale','listed','edited','irrelevant','R','all5'):
        cells=[float(q[outcome][keep].mean())for q in (a,b,c,d,endpoint)]
        uu,vu,uv,vv,end=cells
        pref=((vu-uu)+(vv-uv))/2
        rem=((uv-uu)+(vv-vu))/2
        assert abs((pref+rem)-(vv-uu))<1.e-10
        if outcome not in ('R','all5'):assert vv==end
        output.append(dict(mode=mode,outcome=outcome,U=uu,Vb_Ur=vu,Ub_Vr=uv,V=vv,native=end,total=vv-uu,
                      swap_b=vu-uu,swap_r=uv-uu,preference=pref,response=rem,other=end-vv,tie=flips['U']+flips['V']))
    idx=np.arange(H);old=y[:,0];new=y[:,2]
    def margin(a):return a[idx,1,new]-a[idx,1,old]
    def keypart(z):
        C=clipdata(z,info)[0][:,3:]
        W=estimate('code9',C)
        if mode=='nine_rms':W=W/np.sqrt(np.mean(C**2,axis=(1,2)))[:,None]
        x=np.eye(3)[info['values'][:LIVE*H]]
        h=(x*W[:,:,None]).sum(-2).reshape(H,LIVE,3)
        return margin(h)
    a,b=keypart(u),keypart(v)
    d=dict(prior_U=-margin(bu),prior_V=-margin(bv),effect_U=margin(ru),effect_V=margin(rv),add_U=a,add_V=b,
         residual_U=margin(ru)-a,residual_V=margin(rv)-b,margin_U=margin(bu+ru),margin_V=margin(bv+rv))
    g={k:float(t[keep].mean())for k,t in d.items()}
    g.update(prior_loss=g['prior_U']-g['prior_V'],effect_gain=g['effect_V']-g['effect_U'],
                 add_gain=g['add_V']-g['add_U'],residual_gain=g['residual_V']-g['residual_U'],net=g['margin_V']-g['margin_U'])
    assert abs(g['prior_loss']+g['effect_gain']-g['net'])<1.e-9
    assert abs(g['effect_gain']-g['add_gain']-g['residual_gain'])<1.e-9
    return output,dict(mode=mode,**g)

def combine_arms(obs,assign):
    # All panels represent the same requests and keys. Only the chosen endpoint varies.
    assert assign.shape==(H,)
    panels={}
    for name in ['control','code','rotation']:
        n={'control':H,'code':2*H,'rotation':3*H}[name]
        which=assign.repeat(n//H)
        z=np.stack([o[name][:n]for o in obs])
        raw=obs[0][name].copy()
        raw[:n]=z[which,np.arange(n)]
        panels[name]=raw
    return panels
def report(m='olmo1',pilot=False):
    folder=DEST/('exchange_'+m+('_trial'if pilot else ''))
    fx=[];out=[];marg=[]
    for ds,s,c in product(DSETS,[11]if pilot else SEEDS,COHORTS):
        info=inputs(ds,s,c);runs={}
        for k in (['other']if pilot else ['other','empty']+([f'sched{i}'for i in range(5)]if m=='olmo1'and c=='new'else [])):
            p=find_path(ds,m,s,k)
            z,y,uid,d=verify(p,source(ds,m,s,k),c,info)
            if not runs:base=y,uid
            assert np.array_equal(base[0],y)and np.array_equal(base[1],uid)
            runs[k]=z
        true,g=labels(ds,s,c,info,y)
        allx=np.ones(H,bool)
        contrast={}
        f=dict(ds=ds,model=m,seed=s,cohort=c)
        for k,r in runs.items():
            if k.startswith('sched'):continue
            fx+=fits(r,info,y,true,allx,dict(history=k,**f))
        if pilot:contrast['self']=runs['other'],runs['other'],allx
        else:contrast['blank']=runs['other'],runs['empty'],allx
        if 'sched4'in runs:
            # A repeated key pair shares a packed read at 2i and its distractor is at 2i+1.
            assert np.array_equal(info['mapping'][:H*LIVE],np.arange(2*H).reshape(H,2)[:,[0,0,1]].reshape(-1))
            groups=seq(ds,s)
            keep=np.isin(g,groups)
            locate=np.array([groups.index(t)if t in groups else 0 for t in g])
            visits=np.argsort(np.array(ORDERS),axis=0)
            history=[runs[f'sched{j}']for j in range(4)]
            u,v=[combine_arms(history,visits[locate,j])for j in [0,3]]
            contrast['timing']=u,v,keep
            for k,q in [('first',u),('last',v),('interleaved',runs['sched4'])]:
                fx+=fits(q,info,y,true,keep,dict(history=k,**f))
        for comp,(u,v,keep)in contrast.items():
            obj=dict(comparison=comp,**f)
            for mode in ['nine','nine_rms','three','cycle']:
                contrasts,margin=decomposition(u,v,info,y,keep,mode)
                out.extend(dict(**obj,**z)for z in contrasts)
                marg.append(dict(**obj,**margin))
                if pilot:assert all(abs(n['total'])<1.e-12 for n in contrasts)
        print('processed',ds,s,c,flush=True)
    for name,rows,fields in [('fit',fx,['history','table','scope','assignment']),('effects',out,['comparison','mode','outcome']),
                             ('margins',marg,['comparison','mode'])]:
        save(folder/(name+'.csv'),rows)
        cols=['ds','model','cohort',*fields]
        keys=[v for v in rows[0]if v not in cols+['seed']]
        means=list(grouped(rows,cols,keys,True))
        save(folder/(name+'_means.csv'),means)
        for z in means:
            if z['cohort']!='new':continue
            if name=='fit'and z['assignment']=='unseen'and z['scope']=='live':
                print(z['ds'],z['history'],z['table'],'heldout',*(round(z[h],3)for h in ['n','accuracy','prior','explained','key']))
            if name=='effects'and z['mode']=='nine'and z['outcome']=='F':
                print(z['ds'],z['comparison'],'F, ΔF, swap b, swap r, b contribution, r contribution',
                      *(round(z[k]*100,2)for k in ['U','total','swap_b','swap_r','preference','response']))
if __name__=='__main__':report(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='trial')
