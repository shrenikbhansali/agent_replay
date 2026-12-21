"""361. Check teacher payload, student inputs, and exact outcomes after nonlinear updates."""
from messagelm import args,read,sha,write,ROOT,OUT,boards,AREACODES,unpack
from quotalm import name,build,scripts,SETS,planfile
from quota import original,files as teachfiles,schedule
from pupil import openbook
from structmodel import public
from listgrade import proof
from archive_graph import references,checks,score
from factor307 import write as csvfile
from shop_summary import boot
import sys,time,numpy as np
def grade(area,size,seed):
    source='7'
    original_book,meta_record,a_ids,b_ids=original(area)
    h=read(planfile(area))
    assert h["files"]=={q.name:sha(q)for q in teachfiles()}
    bank=public(source,area)
    z,_=openbook(source,area,bank)
    sampled=schedule(bank.role[z.p],z.i,a_ids,b_ids)
    assert all(h["plans"][k]==u.tolist()for k,u in sampled.items())
    assert h["plans"]["B_common"]==a_ids.tolist()and h["plans"]["request"]==b_ids.tolist()
    assert abs(h["log"][-1]-h["counts"]["opt"][-1])<1.e-5 and max(np.diff(h["log"]))<1.e-5
    del bank
    src,d,r,c=proof(source,area)
    assert read(d/'verified.json')['inputs']==sha(d/'complete.json')
    domain=AREACODES[area]
    dev=boards(domain,'dev')
    ref=references(domain,'dev',dev)
    labels=checks(dev,ref)
    groups=np.array([q['toolset']for q in labels])
    outcomes={};costs=[];files={}
    for tag in (['x','y']if int(seed)==3581 else ['z']):
        x=args(source,area,size,seed,tag)
        [meta]=(ROOT/'runs').glob(name(x)+'_*/complete.json')
        z=meta.parent;v=read(meta)
        files[z.name]=sha(meta)
        assert read(z/'args.json')==vars(x)
        assert v['name']==name(x)and v['gap']<.2
        manifest=read(z/'hashes.json')
        assert all(sha(z/'code'/p)==h for p,h in manifest.items())
        assert manifest=={p.name:sha(p)for p in scripts(x)}
        assert v['plan']==sha(z/'teaching.json')
        plan=read(z/'teaching.json')
        assert plan==build(x) and plan['lists']==sha(planfile(area))and plan['archive']==r['key']and plan['n']==r['n']
        assert list(v['costs'])==SETS[tag]
        for k,item in v['costs'].items():
            assert item['weights']==sha(z/k/'adapter_model.safetensors')
            assert item['trace']==sha(z/(k+'_log.npy'))and item['counts']['steps']==96
            tr=np.load(z/(k+'_log.npy'))
            assert tr.shape==(96,2)and np.isfinite(tr).all()
            p=z/(k+'_dev.npy')
            assert item['scores']==sha(p)
            logits=np.load(p)
            assert np.isfinite(logits).all()
            a=score(dev,ref,unpack(dev,dev,logits))
            outcomes[k]={q:np.asarray([float(t[q])for t in a])for q in ('nodes','path','edgefrac','joint','first','jointtree')}
            costs.append(dict(key=k,source=source,domain=area,model=size,seed=seed,seconds=item['wall'],peak=item['peak'],
                        loss=tr[:,0].mean(),**{q:y.mean()for q,y in outcomes[k].items()},**item['counts']))
            print('result',area,size,k,round(costs[-1]['joint']*100,2),round(costs[-1]['nodes']*100,2),item['counts']['train'])
    out={k+'_'+j:y for k,v in outcomes.items()for j,y in v.items()}
    for lhs in (['BR','opt','RB']if int(seed)==3581 else ['B_common']):
        for k in outcomes:
            if k!=lhs:
                for q in ('joint','nodes','edgefrac'):
                    out[lhs+'-vs-'+k+'_'+q]=outcomes[lhs][q]-outcomes[k][q]
    g=boot(out,groups)
    prefix=OUT/f'lessons361_{source}_{area}_{size}_{seed}'
    def p(k):return prefix.parent/(prefix.name+'_'+k+'.csv')
    csvfile(p('groups'),g);csvfile(p('summary'),costs)
    csvfile(p('cases'),[dict(**row,**{k:y[j]for k,y in out.items()})for j,row in enumerate(labels)])
    print('graded',area,size,write(prefix.with_suffix('.json'),dict(source=files,code=sha(ROOT/'src'/'quotagrade.py'),
                    files={k:sha(p(k)) for k in ('groups','summary','cases')})))
if __name__=='__main__':grade(*sys.argv[1:])

