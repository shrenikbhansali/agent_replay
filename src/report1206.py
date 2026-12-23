"""Paired interventions on the exact same public observations across deployments."""
import sqlite3,os,sys,contextlib
from pathlib import Path
import numpy as np
from collections import defaultdict
from bxproof import ROOT,load,confirm,tasks,freeze,sha
from intervals1168 import Paired
import respond1206 as u
from respond1206 import e,a,b,OUT,PLAN,VIEWS,hx
import report1198 as r
COLS=('both','change','true','solo_true','solo_either','left','right','illegal_solo','illegal_real','illegal_alt','neither','both_neither')
@contextlib.contextmanager
def configuration(env,m):
    original=a.s.pins
    if env=='alf'and m=='qwen3':
        def pins(model,arm):
            return dict(original(model,arm),qwen_panel=sha(ROOT/'src/qwen_panel.py'),thinking=False)
        a.s.pins=pins
    try:yield
    finally:a.s.pins=original
def compute(counts,responses):
    arr=np.stack(counts)
    assert arr.shape[0]==4 and arr.shape[2]==4
    assert np.all((arr==0)|(arr==1))and np.all(arr[:,:,1:].sum(axis=2)<=arr[:,:,0])
    solo,real,left,right=arr
    changed=np.array([x!=y for x,y in zip(responses[2],responses[3],strict=True)])
    both=left[:,2]*right[:,3]
    assert np.all(both<=changed)
    alt=solo[:,2]+solo[:,3]
    return np.stack([both,changed,real[:,1],solo[:,1],alt,left[:,2],right[:,3],1-solo[:,0],1-real[:,0],
                     1-(left[:,0]+right[:,0])/2.,1-alt,both*(1-alt)],axis=1)
def collect(tags):
    runs={};grid=defaultdict(dict);panels={};inputs={};units={};keys={};labels={}
    for t in tasks(tags,'respond1206'):
        job=t['job'];node=OUT/job;args=t['args'];env,m,recipe,tag,prior=args
        info,meta=confirm(OUT,t)
        seed,origin=u.ref(args)
        assert meta['gpu']=='h100'and meta['seed']==seed and info['args']==args
        with configuration(env,m):assert info['pins']==u.pins(args,origin)
        if env not in panels:
            base,groups=r.units(env)
            table=e.records(env)
            assert [z['key']for z in table]==base
            mask=[z['status']=='eligible'for z in table]
            panels[env]=dict(eligible=mask,groups=groups)
            units[env]=[v for ok,v in zip(mask,groups,strict=True)if ok]
            keys[env]=hx([v for ok,v in zip(mask,base,strict=True)if ok])
        if origin:
            assert info['state']==origin['state']and info['training']==origin['training']
            prior_spec=origin['args'];_,_,_,donor,arm,v,group,mode=prior_spec[:8]
            groupname='/'.join([donor,arm,group])
            condition=('/'.join((v,mode))if recipe=='match'else'/'.join((v,mode,prior_spec[-1])))
        else:
            groupname='original';condition=recipe
        counts=[];responses=[]
        for name in VIEWS:
            view=load(node/(name+'.json'));metrics=info['metrics'][name]
            assert view['keys']==keys[env]and len(view['counts'])==len(units[env])==metrics['n']
            assert np.array_equal(np.sum(view['counts'],axis=0),metrics['sum'])
            assert view['prompts']==metrics['prompts']==inputs.setdefault((env,m,name),view['prompts'])
            assert labels.setdefault(env,metrics['options'])==metrics['options']
            counts.append(view['counts']);responses.append(view['responses'])
        y=compute(counts,responses)
        runs[job]=dict(meta,weights=info['state'],outcomes=y.tolist())
        slot=grid[env,m,groupname,condition]
        assert seed not in slot
        slot[seed]=y
    assert runs
    return panels,units,grid,runs
def rules():
    out={'increase_help':[(1,'cue/cue'),(-1,'cue/none')],
         'increase_solo':[(1,'none/cue'),(-1,'none/none')],
         'visible_collection':[(1,'cue/cue'),(-1,'none/cue')],
         'hidden_collection':[(1,'cue/none'),(-1,'none/none')],
         'experience_as_recorded':[(1,'cue/cue'),(-1,'none/none')],
         'practice':[(1,'expertA'),(-1,'expertI')],
         'vs_untrained':[(1,'expertA'),(-1,'base')],
         'mixed_vs_assisted':[(1,'expertM'),(-1,'expertA')]}
    out['D']=out['increase_help']+[(-z,n)for z,n in out['increase_solo']]
    for mode in ('cue','none'):
        out['exchange_'+mode]=[(.5,'cue/'+mode),(-.5,'cue/'+mode+'/swap'),(.5,'none/'+mode+'/swap'),(-.5,'none/'+mode)]
    return out
def analyze(units,grid):
    stats={};changes={};memo={}
    def summarize(env,y):
        k=len(y)
        if (env,k)not in memo:memo[env,k]=Paired(units[env],k,1206)
        sampler=memo[env,k]
        return {v:sampler.effect(y[:,:,j])for j,v in enumerate(COLS)}
    for key,values in sorted(grid.items()):
        ks=sorted(values);y=np.stack([values[k]for k in ks]);n=int(y[:,:,-2].sum())
        val=summarize(key[0],y)
        name='/'.join(key)
        stats[name]=dict(seeds=ks,n=y.shape[1],counts=y[:,:,0].sum(axis=1).tolist(),estimates=val,
                         subset=n,conditional=float(100*y[:,:,-1].sum()/n)if n else None)
        print(name,stats[name]['counts'],round(val['both']['mean'],2),flush=True)
    for top in sorted(set(k[:-1]for k in grid)):
        for term,items in rules().items():
            groups=[grid.get(top+(n,),{})for _,n in items]
            seeds=sorted(set.intersection(*(set(g)for g in groups)))
            if not seeds:continue
            delta=sum(z*np.stack([group[s]for s in seeds])for (z,_),group in zip(items,groups,strict=True))
            label='/'.join(top+(term,))
            changes[label]=dict(seeds=seeds,estimates=summarize(top[0],delta))
            print(label,round(changes[label]['estimates']['both']['mean'],2),flush=True)
    return stats,changes
def report(name,tags):
    panels,units,grid,runs=collect(tags)
    stats,changes=analyze(units,grid)
    files=(Path(__file__),Path(u.__file__),Path(e.__file__),Path(r.__file__),ROOT/'src/bxproof.py',
           ROOT/'src/intervals1168.py',PLAN,e.PROOF,e.PANEL)
    freeze(OUT/(name+'.json'),dict(columns=COLS,panels=panels,cells=stats,contrasts=changes,
          runs=runs,terms=rules(),sources={str(v.relative_to(ROOT)):sha(v)for v in files},job=os.environ['SLURM_JOB_ID']))
def test():
    count=np.zeros((4,8,4),dtype=int)
    count[:,:,0]=1;count[2,:5,2]=1;count[3,:3,3]=1
    ans=[['a']*8]*3+[['b']*8]
    z=compute(count,ans)
    x=np.zeros_like(z)
    grid={('alf','model','family',k):{1:v}for k,v in
          [('cue/cue',z),('cue/none',x),('none/cue',x),('none/none',x)]}
    stats,changes=analyze({'alf':list(range(8))},grid)
    assert changes['alf/model/family/D']['estimates']['both']['mean']==37.5
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='test':test()
    else:report(sys.argv[1],sys.argv[2:])
