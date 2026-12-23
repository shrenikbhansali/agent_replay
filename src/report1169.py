"""Cross the Qwen practice policies and testing views using checked ALFWorld receipts."""
import sqlite3,sys,collections,json
from pathlib import Path
from bxproof import tasks,confirm,read,load,sha,ROOT,freeze
from intervals1168 import Paired
import qwen1169 as q
import numpy as np
ARMS=['memory','visible','hide','mix','show','base']
VIEWS={'probe':('fit','probe'),'stream':('stream','both')}
def summaries(tags):
    runs={};refs={};fits={};panels={};outcomes={};input_labels={}
    for t in tasks(tags,'qwen1169'):
        kind,arm,seed,source=t['args'];job=t['job']
        path=q.s.OUT if kind=='fit'else q.OUT
        info,rec=confirm(path,t);key=(kind,arm,seed)
        z=read(path/job/'trace.jsonl')
        assert q.s.metrics(z)==info['metrics']and len(z)==120 and rec['model']=='qwen3'
        if kind=='fit':
            assert info['args']==['qwen3',seed,arm,'none','120']
            if arm!='base':
                fits[arm,seed]=(job,info['digests']['adapter.safetensors'])
                expr=info['training']
                assert expr['labels']==input_labels.setdefault(seed,expr['labels']) and expr['games']==222
                assert expr['stats']['n']==1776
                if arm in ('hide','mix','show'):assert expr['counts']['cue']==888
        else:
            assert info['args']==['qwen3',source,'guard'if kind=='guard'else'free',
                                  'none'if kind in ('guard','stream')else'cue','120']
            if arm!='base':refs[key]=(source,info['source']['adapter'])
        split='stream'if kind in ('stream','both')else'probe'
        index=[(v['key'],v['family'],v['room'])for v in z]
        assert index==panels.setdefault(split,index) and key not in runs
        runs[key]=rec
        outcomes[key]=np.array([[int(v['win']),int(v['win']and len(v['steps'])<=10),
                                  len(v['steps'])if v['win']else 50]for v in z])
    assert all(fits[arm,seed]==source for (_,arm,seed),source in refs.items())
    report={};groups={}
    contrasts=[('memory','visible'),('hide','show'),('hide','mix'),('hide','memory'),('mix','memory'),
               ('memory','base'),('visible','base'),('mix','show'),('show','visible')]
    for split,idx in panels.items():
        loc=[z[2]for z in idx];groups[split]=len(set(loc))
        pair=VIEWS[split]
        for a,b in contrasts:
            kinds=[*pair]+(['guard']if split=='probe'else [])
            for j,kind in enumerate(kinds):
                for xs in [(kind,),pair]if j==0 else [(kind,)]:
                    valid=sorted({seed for k,arm,seed in runs if k==xs[0]and arm==a and
                                  all((v,u,seed)in runs for u in (a,b)for v in xs)})
                    if not valid:continue
                    assert len({runs[k,u,y]['device']for k in xs for u in (a,b)for y in valid})==1
                    ci=Paired(loc,len(valid),1169)
                    name='.'.join([split,'cross'if len(xs)>1 else kind,a,b])
                    rec={'seeds':valid}
                    for col,metric in enumerate(('wins','fast','cost')):
                        arr=[np.stack([outcomes[v,u,seed][:,col]for seed in valid])for u in (a,b)for v in xs]
                        fun=ci.display if len(xs)>1 else ci.change
                        rec[metric]=fun(*arr,scale=1 if col==2 else 100)
                    report[name]=rec
    public={}
    for key,rec in runs.items():
        public['.'.join(key)]={**rec,'outcomes':outcomes[key].tolist()}
    units={k:[[f,sorted({x[2]for x in idx}).index(room)]for _,f,room in idx]for k,idx in panels.items()}
    return dict(sources={f.name:sha(f)for f in (Path(__file__),ROOT/'src/intervals1168.py',ROOT/'src/bxproof.py',q.PLAN)},
                runs=public,units=units,groups=groups,contrasts=report)
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    data=summaries(tags)
    assert len(data['runs'])>=2
    for k,r in sorted(data['runs'].items()):print(k,r['job'],r['score']['wins'],flush=True)
    freeze(q.OUT/(name+'.json'),data)
