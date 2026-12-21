"""365. Verify that all skill measurements precede the first presentation of every probe task."""
from pivotal import ROOT,OUT,name,args,scripts,dictionary,draw,plan,probe,read,write,sha,boards,text,unpack,locate,AREACODES,POLICIES,FIXED
from archive_graph import references,checks,score
from factor307 import write as csvfile
from shop_summary import boot
from listgrade import proof
from collections import Counter
import sys,time,numpy as np
def check(area,size,seed,policy):
    tick=time.monotonic()
    alpha=AREACODES[area]
    x=args('7',area,size,seed,policy)
    [p]=(ROOT/'runs').glob(name(x)+'_*/complete.json')
    d=p.parent;h=read(p)
    assert read(d/'args.json')==vars(x)
    assert h['name']==name(x)and h['gap']<.2
    manifest=read(d/'hashes.json')
    assert manifest=={q.name:sha(q)for q in scripts(x)}
    assert all(sha(d/'code'/k)==f for k,f in manifest.items())
    assert h['plan']==sha(d/'plan.json')
    record=read(d/'plan.json')
    key,hits,pairs=dictionary(area)
    assert key==record['archive']and record['n']==len(pairs)
    tr=boards(alpha,'stream')
    gen=draw(x.seed,hits,pairs)
    visible=set();states=[];ids=[]
    assert len(record['groups'])==4
    for i,(b,r)in enumerate(zip(gen,record['groups'])):
        assert b==r['before']and set(b['probe']).isdisjoint(visible)
        if policy=='test':
            v=r['probe'];path=d/v['path']
            assert sha(path)==v['sha'] and v['path']==f'probe{i}.npy'
            actual=np.load(path)
            assert actual.shape==(v['calls'],)and np.isfinite(actual).all()
            n,table=probe(tr,hits,b['probe'],actual)
            assert v['tab']==table and np.sum(table)==48
            states.append(dict(study=365,area=area,size=size,seed=seed,stage=i,quota=n,n_tasks=48,
                 both_wrong=table[0][0],wrong_nodes=table[0][1],wrong_links=table[1][0],both_right=table[1][1],calls=len(actual)))
        else:
            n=FIXED[policy];assert not r['probe']
        assert r['quota']==n
        seq,_=plan(b,n,pairs)
        assert seq==r['ids']and len(seq)==384
        visible.update(pairs[j][0]for j in seq)
        ids.extend(seq)
        assert r['after']['steps']==(i+1)*24
    assert h['before']==record['groups'][-1]['after']
    assert h['counts']['steps']==96 and len(ids)==1536
    assert h['trace']==sha(d/'steps.npy')and h['weights']==sha(d/'adapter'/'adapter_model.safetensors')
    a=np.load(d/'steps.npy')
    assert a.shape==(96,2)and np.isfinite(a).all()and np.all(a[:,0]>=0)
    assert h['scores']==sha(d/'dev.npy')
    y=np.load(d/'dev.npy')
    assert y.shape==(h['n'],)and np.isfinite(y).all()
    costs=dict(area=area,learner=size,seed=seed,key=policy,job=d.name,
            quota=sum(g['quota']for g in record['groups']),questions=len(visible),pairs=len(set(ids)),train=h['counts']['train'],probe=h['before']['eval'],
            eval=h['counts']['eval']-h['before']['eval'],steps=h['counts']['steps'],seconds=h['elapsed'],peak=h['peak'],loss=float(a[:,0].mean()))
    return y,states,costs,sha(p),record
def grade(area,size,seed):
    src,d,r,c=proof('7',area)
    assert read(d/'verified.json')['inputs']==sha(d/'complete.json')
    allscores={};grads=[];jobs={};logs={}
    for k in POLICIES:
        y,t,n,j,book=check(area,size,seed,k)
        assert r['key']==book['archive']and r['n']==book['n']
        allscores[k]=y;grads.extend(t);jobs[n['job']]=j;logs[k]=n
    alpha=AREACODES[area];dv=boards(alpha,'dev')
    ref=references(alpha,'dev',dv)
    keep=checks(dv,ref)
    group=np.array([y['toolset']for y in keep]);a={}
    for k,s in allscores.items():
        rates=score(dv,ref,unpack(dv,dv,s))
        for metric in ('joint','nodes','path','edgefrac','jointtree'):
            z=np.array([float(r[metric])for r in rates])
            a[k+'_'+metric]=z
            logs[k][metric]=z.mean()
        print('result',size,area,k,logs[k]['quota'],*[round(100*logs[k][q],3)for q in ('joint','nodes','path')])
    for k,l in [('test','edge'),('test','even'),('test','tools'),('edge','even'),('edge','tools'),('even','tools')]:
        for m in ('joint','nodes','path'):a[k+'-'+l+'_'+m]=a[k+'_'+m]-a[l+'_'+m]
    g=boot(a,group);region=OUT/f'decide365_{area}_{size}_{seed}'
    def f(k):return region.parent/(region.name+'_'+k+'.csv')
    csvfile(f('groups'),g);csvfile(f('cost'),list(logs.values()));csvfile(f('states'),grads)
    csvfile(f('cases'),[dict(**row,**{k:y[j]for k,y in a.items()})for j,row in enumerate(keep)])
    print('sealed',write(region.with_suffix('.json'),dict(jobs=jobs,source=sha(ROOT/'src'/'pivotgrade.py'),
        files={k:sha(f(k))for k in ('groups','cost','states','cases')})))
if __name__=='__main__':grade(*sys.argv[1:])
