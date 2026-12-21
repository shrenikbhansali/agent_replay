"""330. Grade sealed 4-way recommendations with verified goal-family controls."""
from inspect_summary import references,HOME,lists,OUT,ROOT,read,sha,boot,table
from pathlib import Path
import sys,numpy as np
def verified(m,p):
    d,=[q for q in (ROOT/'runs').glob('joint330_'+m+'_'+p+'_*')if(q/'audit.json').exists()]
    a=read(d/'audit.json');file=d/'complete.json'
    assert a['source']==sha(file)and a['file']==sha(ROOT/'src'/'oneaudit.py')
    meta=read(file)
    f=d/'predict.npz'
    assert meta['files']['predict']==sha(f)
    stats={k:v for block in meta['reports'].values()for k,v in block['rows'].items()}
    with np.load(f,allow_pickle=False)as x:return meta,stats,dict(x.items())
def world():
    ref,obs,order=references()
    ids=[u for u,g,r in ref]
    d=read(HOME/'families309.json');assert d['streams']==sha(lists())
    own=np.array([d['pool'][u]=='A'for u in ids]);assert own.sum()==354
    groups=np.array([g for u,g,r in ref])
    seen=np.array([d['seen']['3000'][u]for u in ids],bool)
    assert len(set(groups))==221
    return ids,groups,obs,own,seen
def grade(m):
    z,t,A=verified(m,'A')
    c,f,B=verified(m,'B')
    ids,g,Y,h,seen=world()
    assert z['dev']==c['dev']==ids and set(t)==set(f)and set(A)==set(B)
    rows=[];vals=[]
    for scene,fold,q in [('away',~h,np.ones(len(h),bool)),('home',h,seen),('all',h,np.ones(len(h),bool))]:
        groups=g[q]
        def mix(k):return np.where(fold,A[k],B[k])[...,q]
        def access(key,v):return Y[key][q][np.arange(q.sum()),v]
        def vector(k):return access('success',mix(k))
        baseline=vector('prior')
        prob={}
        for k in A:
            action=mix(k)
            score=access('success',action)
            r=access('reward',action)
            fam=k.split('_')[0]
            ref=mix((fam if fam+'_all'in A else 'joint')+'_all')
            u=score.reshape(-1,len(groups))
            s=u.mean(1)
            prob[k]=u.mean(0)
            data=dict(size=m,scene=scene,condition=k,goals=len(groups),families=len(set(groups)),reps=len(u),
             success=score.mean(),lower=np.quantile(s,.025),upper=np.quantile(s,.975),std=s.std(),mcse=s.std()/len(s)**.5,
             reward=r.mean(),delta=(score-baseline).mean(),match=(action==ref).mean(),cross=(action==mix('joint_all')).mean())
            a=t.get(k,{});b=f.get(k,{})
            for key in ('regret','bound','attempt','cost'):
                data[key]=np.mean([a.get(key,0.),b.get(key,0.)])
            if k.endswith('_all'):data['cost']=4*2999.5
            rows.append(data)
            if scene=='away'and (k in ['prior','network','joint_all','joint_1_design_mid','joint_1_uniform_mid','joint_1_design_low','joint_1_design_pos','joint_1_policy_mid','joint_1_policy_pos','joint_4_design_mid','joint_4_uniform_mid','joint_1_external_mid','equal_1_design_pos','rm_1_design_pos','raw_1_design_pos','rule_1_design_pos','wr_1_design_pos','rm_all','raw_all','rule_all','wr_all']):
                print('%4s %-22s %.3f (%.3f) match %.2f, regret %.1f/%.1f, attempt %.3f'%(m,k,100*score.mean(),100*s.std(),100*data['match'],data['regret'],data['bound'],data['attempt']),flush=True)
        pairs={}
        for b in ['mid','low','pos']:
            for den in [1,4]:
                a='joint_'+str(den)+'_design_'+b
                for key in ['prior','rm_'+str(den)+'_design_'+b,'joint_'+str(den)+'_uniform_'+b,'joint_'+str(den)+'_policy_'+b,'joint_all','wr_'+str(den)+'_design_'+b]:
                    pairs[a+'-vs-'+key]=prob[a]-prob[key]
        for k in ['joint','raw','rm','rule','wr']:
            for label in ['_all','_1_design_pos','_1_design_mid']:pairs[k+label+'-vs-prior']=prob[k+label]-prob['prior']
        vals.extend(dict(size=m,scene=scene,**x)for x in boot(pairs,groups))
    for k,a in [('stats',rows),('groups',vals)]:
        d=OUT/('joint330_'+m+'_'+k+'.csv')
        assert not d.exists()
        table(d,a)
    print('graded',m,len(rows),len(vals),flush=True)
if __name__=='__main__':
    for m in sys.argv[1:]:grade(m)

