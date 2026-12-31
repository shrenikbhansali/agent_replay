"""Sensitivity of the two development tasks to three instruction-model verdicts."""
from pathlib import Path
import os,sys,json
from dataclasses import replace
import numpy as np
from rank2 import direct_score as d, direct_encode as enc, identity_rbench as rb
from rank2.identity_data import DIR,ROOT,LOCK,sha
from rank2.identity_fit import fit
from rank2.identity_verify import Shared,DRAWS,SEED
from rank2.identity_format import inputs as format_controls
from rank2.identity_assess import info
from rank2.rbench_bank import cohort
from rank2.expansion import winners,order,grade,BASIS,random_control
from rank2.expansion_assess import uniform_curves
from rank2.menu import offsets
from rank2.decision import save

DIRECT=sorted(enc.MODELS)
RM=rb.TAGS
TASKS=rb.TASKS

def family(s):
    v=s.lower()
    for key in ['qwen','llama']:
        if key in v:return key
    if v.startswith(('openthinker','fin-r1')):return 'qwen'
    for key in ['deepseek','glm','intern','gpt','gemini','gemma','claude','granite','kimi','minicpm','mimo','nvidia']:
        if v.startswith(key):return key
    raise ValueError('Unregistered displayed ID')

def sources(a,b):
    bank=rb.enrollment()[0]
    rec=bank['suites'][b.task]
    idx,g,_=rb.ids(bank,b.task)
    def ix(side):return [i for i,u in enumerate(g) if rb.part(u)==side]
    select=ix('select');assess=ix('assess')
    assert rec['systems']==b.systems
    for keys,table in [(select,a),(assess,b)]:
        assert (['rbench:'+g[i] for i in keys]==table.groups.tolist() and
            [rb.hid(b.task+'/'+str(idx[i])) for i in keys]==table.ids.tolist())
    fail,zero,body,good,ordinary,weighted,lengths,refs=format_controls(a,b)
    rows=rb.load(b.task,b.systems)
    length=np.array([[len(rb_solution(system[idx[i]],b.task)) for system in rows] for i in assess],float)
    logs=[(lengths>8192).any(0)]
    val=[];masses={};evidence={}
    for tag in DIRECT:
        score,proof=d.process(tag,b.task)
        path=DIR/f'direct_{tag}_{b.task}.json'
        assert proof==json.loads(path.read_text()) and proof['parity']['pearson']>=.98
        x,z=enc.load(tag,b.task)
        assert score.shape[:2]==x['raw'].shape and np.isfinite(score).all()
        val.append(score[:,:,0].astype(float));logs.append(x['raw'][assess]>8192)
        masses[tag]=score[assess,:,1].astype(float)
        evidence[tag]=sha(path)
    direct=np.stack(val,axis=2)
    return (replace(a,judges=DIRECT,scores=direct[select]),replace(b,judges=DIRECT,scores=direct[assess]),
            dict(fail=fail,zero=zero,blank=~body,format=~good,clip=np.logical_or.reduce(logs),
                 ordinary=ordinary,weighted=weighted,length=length,mass=masses),evidence)

def rb_solution(row,task):
    from rank2.rbench_bank import solution
    if task=='livecodebench':return (row.get('prediction') or '').strip()
    return solution(row,task).strip()

def rosters(a):
    seq=order(a)
    names=a.systems
    left=set();keep=[]
    for j in seq:
        label=family(names[j])
        if label not in left:
            left.add(label);keep.append(int(j))
    return dict(full=list(range(len(names))),common=[names.index(t) for t in cohort()],
                one_per_family=sorted(keep),
                without_qwen_llama=[i for i,t in enumerate(names) if family(t) not in {'llama','qwen'}])

def restrict(table,cols):
    assert cols==sorted(set(cols))
    return replace(table,systems=[table.systems[i] for i in cols],scores=table.scores[:,cols,:],y=table.y[:,cols])

def models(a,b):
    choice,criteria,eps=fit(a)
    fields={};beta={}
    for j,tag in enumerate(a.judges):
        fields[tag]=b.scores[:,:,j]
        fields[tag+'_offset'],beta[tag]=offsets(a.scores[:,:,j],b.scores[:,:,j],a.y,a.w)
    p=a.judges[choice['Pair']];q=a.judges[choice['Full']]
    fields.update(P=fields[p],F=fields[q],O=fields[p+'_offset'])
    return fields,dict(P=p,F=q,agreement=criteria['Pair'].tolist(),threshold=eps.tolist(),beta=beta)

def test_margin(score,y,order,width,eps):
    x=score[:,order[:width]];v=y[:,order[:width]]
    # Outer limits under an absolute maximum-to-winner gap at most eps.
    d=x.max(1,keepdims=True)-x
    choices=d<=eps
    assert choices.any(1).all()
    values=np.take_along_axis(v,choices.argmax(1)[:,None],axis=1)[:,0]
    return dict(tied=choices.sum(1)>1,opposite=(v*choices).max(1)>np.where(choices,v,1).min(1),
                low=np.where(choices,v,1).min(1),high=np.where(choices,v,0).max(1),early=values)
def run_methods(a,b,da,db,cols,tags,view,name):
    seq=order(a);y=b.y
    r,rr=models(a,b);m,mm=models(da,db)
    assert np.array_equal(seq,order(da)) and np.array_equal(da.y,a.y) and np.array_equal(db.y,b.y)
    fields={'reward_'+k:v for k,v in r.items()}|{'direct_'+k:v for k,v in m.items()}
    length=tags['length'][:,cols]
    fields['shortest']=np.where(length>0,-length,-1.e12)
    fields['longest']=length
    errors={k:tags[k][:,cols] for k in ['fail','zero','blank','format','clip']}
    rows={};curves={}
    for method,x in fields.items():
        u=winners(seq,x)
        z=grade(y,u)
        q=z[:,BASIS]
        curves[method]=z
        for key,j in [('H',0),('S',1),('A',2)]:
            rows[method+'/'+key]=q[:,j]
        for flag,mask in errors.items():rows[method+'/'+flag]=grade(mask,u)[:,-1]
        if method.startswith('direct_') and method[7:] in DIRECT:
            tag=method[7:]
            mass=tags['mass'][tag][:,cols]
            rows[method+'/mass']=mass.mean(1)
            rows[method+'/mass_chosen']=grade(mass,u)[:,-1]
            for width in [4,len(seq)]:
                for eps in [0.,.25,.5,1.,2.]:
                    for key,v in test_margin(x,y,seq,width,eps).items():
                        rows[f'{method}/width{width}/gap{eps}/{key}']=v
        if method in ['direct_P','reward_P']:
            curves[method+'_uniform']=uniform_curves(x[:,seq],y[:,seq])
            draw,forced=random_control(seq,x)
            rows[method+'/random']=(draw*y).sum(1);rows[method+'/forced']=(forced*y).sum(1)
    for suffix in ['','_offset']:
        curves['mean'+suffix]=np.mean([curves['direct_'+tag+suffix] for tag in DIRECT],axis=0)
    curves['oracle']=np.maximum.accumulate(y[:,seq],axis=1)
    if name=='full':
        for key in ['ordinary','weighted']:rows['vote/'+key]=(tags[key]*y).sum(1)
    for key,v in curves.items():
        for k,j in zip('HSA',BASIS):rows[key+'/'+k]=v[:,j]
        rows[key+'/A-S']=v[:,-1]-v[:,3];rows[key+'/A-H']=v[:,-1]-v[:,0]
        for other in ['reward_P','reward_O']:
            for label,j in [('A',-1),('S',3)]:
                rows[key+'/'+label+'-'+other]=v[:,j]-curves[other][:,j]
    result=view.reduce(100*np.column_stack(list(rows.values())))
    return dict(methods=dict(reward=rr,direct=mm),order=[a.systems[j] for j in seq],
                curves={k:(100*b.w@v).tolist() for k,v in curves.items()},
                statistics={k:info(v,d) for k,v,d in zip(rows,result.value,result.draw.T)})

def run():
    base=Shared()
    reports={}
    for k,(a,b) in rb.rbench(True).items():
        da,db,tags,pins=sources(a,b)
        choices={};panels=rosters(a)
        for label,cols in panels.items():
            assert len(cols)>=8
            v=base.view(b,b.w)
            sub=[restrict(x,cols) for x in [a,b,da,db]]
            if label=='full':sub=[a,b,da,db]
            choices[label]=run_methods(*sub,cols,tags,v,label)
            print('roster',k,label,flush=True)
        checks={}
        for key in ['fail','clip','format','blank']:
            keep=~tags[key].any(1)
            checks[key]=dict(n=int(keep.sum()),components=len(set(b.groups[keep])))
            if checks[key]['components']<2:continue
            e=b.subset(keep)
            tags1={k:(x[keep] if k!='mass' else {t:q[keep] for t,q in x.items()}) for k,x in tags.items()}
            checks[key]['result']=run_methods(a,e,da,db.subset(keep),panels['full'],tags1,base.view(e,e.w),'subset')
        z=json.loads((DIR/'expansion_development.json').read_text())['panels'][k]
        primary=choices['full']
        assert primary['methods']['reward']['P']==RM[z['locked_forecast']['judge']]
        assert np.allclose(primary['curves']['reward_P'],100*np.array(z['profiles']['Pair']['value']))
        reports[k]=dict(banks=pins,rosters=choices,check=checks)
    paths=[Path(__file__).resolve(),ROOT/'prereg/rank2_direct.md',ROOT/'prereg/rank2_direct_details.md',
           ROOT/'rank2/direct_score.py',DIR/'expansion_development.json',LOCK['rbench']]
    detail=dict(job=os.environ['SLURM_JOB_ID'],pins={str(p.relative_to(ROOT)):sha(p) for p in paths},
                panels=reports,seed=SEED,draws=DRAWS)
    save(Path(os.environ['RANK_PRIVATE'])/'direct_assess.json',detail)
    print('PASS',len(reports))

def test():
    from rank2.identity_data import Table
    from rank2.mt_inference import Resampling
    rng=np.random.default_rng(821)
    make=lambda i,n,tags:Table('trial','X',[str(i+100) for i in range(16)],tags,np.arange(i,i+n),
                   np.arange(i,i+n),rng.integers(0,5,(n,16,len(tags))).astype(float),rng.integers(0,2,(n,16)).astype(float))
    a=make(1,51,RM);b=make(52,56,RM)
    c=replace(make(1,51,DIRECT),y=a.y);d0=replace(make(52,56,DIRECT),y=b.y)
    masks={k:rng.random(b.y.shape)<.1 for k in ['fail','zero','blank','format','clip']}
    masks.update(length=rng.integers(0,10,b.y.shape),ordinary=b.y*0+1/16,weighted=b.y*0+1/16,
                 mass={k:rng.random(b.y.shape) for k in DIRECT})
    base=Resampling({'trial':b},200)
    result=run_methods(a,b,c,d0,list(range(16)),masks,base.view(b,b.w),'full')
    for t in DIRECT:
        e=result['statistics']['direct_'+t+'/width16/gap0.0/early']
        assert abs(e['estimate']-result['curves']['direct_'+t][-1])<1.e-12
    for rec in json.loads(LOCK['rbench'].read_text())['panels'].values():
        for t in rec['systems']:assert family(t)
    print('PASS',len(result['statistics']))
if __name__=='__main__':{'test':test,'run':run}[sys.argv[1]]()
