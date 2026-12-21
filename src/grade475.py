"""Report all three panels, including same-model baselines and real processing costs."""
from seal475 import location,verified,TRAIN,sha,read,write,Path,sys,os,SEEDS,ROOT
from grade466 import assess,first,load,REF,sig
from board475 import load as approvals
from eval473 import execute,summary
from querystats import dump,csvfile
from schoolscore import execute as execute_spider
from queryoracle import lookup,checks
from refresh import public
from collections import defaultdict
import numpy as np,json
PAIRS=('MD','ZD','ZM','GM','HG','CH','CG','CM','CD','HD','GD')
def average(dst,what,tags,by,labels):
    fx={};rows=[]
    seedscore={}
    for actor,z in by.items():
        rows.append(dict(run=actor,**{k:np.mean(x)for k,x in z.items()}))
    for name in sorted(set(tags.values())):
        runs=[v for k,v in by.items()if tags[k]==name]
        seedscore[name]={f:np.stack([s[f]for s in runs]).astype(float).mean(0)for f in runs[0]}
        fx.update({name+'_'+f:x for f,x in seedscore[name].items()})
    for x,y in PAIRS:
        for f,k in seedscore[x].items():fx[x+'-'+y+'_'+f]=k-seedscore[y][f]
    csvfile(dst/(what+'_draw.csv'),rows)
    dump(dst,what,labels,np.ones(len(labels),bool),fx)
def language(dst,gen,tags):
    doc=load();ids=doc['ids'];keys=list(gen)
    exe,n=first(doc,gen)
    ref=read(REF);assert ref['files']==sig()
    y,count=assess(doc,gen,exe,keys,ref['answers'])
    by={}
    for j,k in enumerate(keys):
        by[k]=dict(accuracy=y['pass_count'][j]==32,single=y['pass_count'][j]>0,opposite=y['foil'][j],
           valid=y['run_count'][j]==32,inp=[gen[k][u]['inp']for u in ids],out=[gen[k][u]['out']for u in ids])
    op=np.array([ref['answers'][u]['op']for u in ids])
    average(dst,'language',tags,by,op)
    return count
def spider(dst,gen,tags):
    data=public();ids=data['dev'];db=np.array([data['work'][u]['db']for u in ids])
    Q={k:{u:q[u]['sql']for u in ids}for k,q in gen.items()}
    exe,n=execute_spider(data,Q)
    truth,_=lookup('7',4)
    by={}
    for k,c in gen.items():
        def result(u):
            r=truth[u];fp=exe[u][k][1]
            return bool(r and fp and r[1]==fp[r[0]])
        by[k]=dict(accuracy=[result(u)for u in ids],valid=[bool(exe[u][k][1])for u in ids],
                 inp=[c[u]['inp']for u in ids],out=[c[u]['out']for u in ids],truncated=[not c[u]['eos']for u in ids])
    average(dst,'source',tags,by,db)
    return dict(n=n,labels=checks('7',4),missing=sum(truth[u]is None for u in ids))
def run(stage,test=False):
    d=location(stage)
    if test:
        from seal475 import tok,baselines
        import tempfile
        tmp=tempfile.TemporaryDirectory();d=Path(tmp.name)
        cases=baselines(tok('olmo7'),SEEDS[:1])[0]
        for a in TRAIN:cases[a+'3731']=cases['M3731']
    else:cases=verified(stage)
    assert not (d/'graded.json').exists()
    tags={k:k[0]for k in cases}
    def panel(name):return {k:q[name]for k,q in cases.items()}
    z=execute(panel('local'))
    np.savez_compressed(d/'cases.npz',**z)
    scores=summary(d,z,tags,PAIRS)
    b=language(d,panel('language'),tags)
    a=spider(d,panel('source'),tags)
    costs=approvals()['costs']
    per=[]
    for actor,case in cases.items():
        inp,targets,padded=costs[actor[0]][actor[1:]]
        row=dict(run=actor,train_input=inp,targets=targets,padded=padded)
        for view,vals in case.items():
            for metric in ('inp','out'):row[view+'_'+metric]=sum(q[metric]for q in vals.values())
            row[view+'_truncated']=sum(not q['eos']for q in vals.values())
        per.append(row)
    csvfile(d/'cost.csv',per)
    if test:
        assert scores['C-M_U_accuracy']['mean']==0 and scores['C-D_U_accuracy']['mean']<0
        print('validated all panels and equal-policy check')
    else:
        print('graded',write(d/'graded.json',dict(files={p.name:sha(p)for p in [d/'cases.npz',*d.glob('*.csv')]},
         seal=sha(d/'seal.json'),scripts={p.name:sha(p)for p in [Path(__file__),ROOT/'src/eval473.py',ROOT/'src/grade466.py']},
         source=a,language=b,world=sha(REF),executions=z['count'])))
if __name__=='__main__':
    os.umask(0o077);run('one'if sys.argv[1]=='test'else sys.argv[1],sys.argv[1]=='test')
