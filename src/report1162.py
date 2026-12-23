"""Rebind actual WebShop purchases, verify price/option controls and pair assistance effects by query."""
import sqlite3,sys,json,collections
from pathlib import Path
import numpy as np
import purchase1159 as p, checkout1159 as ck, evidence1162 as a
from purchase1159 import ROOT,sha,hx,put,read,sh
def aggregate(study,report):
    assert study in (1159,1162)
    if study==1162:
        a.configure();ck.OUT=a.OUT
    probe=p.records('probe')
    result=read(report)
    model,designs,files,picks=ck.selections(list(result['source']))
    assert files==result['source']and list(model)==result['model'] and result['code']in (sha(Path(ck.__file__)),sha(ROOT/'logs/checkout1159_r1.py'))
    for job in designs.values():
        d=p.OUT/job
        x=read(d/'checked.json')
        assert x['files']['scores.json']==sha(d/'scores.json')
        for k,v in read(d/'scores.json').items():assert np.array_equal(x['picks'][k],np.asarray(v).argmax(axis=2))
    data={};steps=0
    for job,digest in result['shards'].items():
        folder=p.OUT/'purchases'/job
        assert digest==sha(folder/'complete.json')
        proof=read(folder/'complete.json')
        assert proof['orders']==sha(folder/'orders.jsonl') and proof['files']==files
        n=actions=0
        for line in (folder/'orders.jsonl').read_text().splitlines():
            (i,assist,choice),trace=json.loads(line);r=probe[i]
            before=7 if assist else 1
            assert type(assist)==bool and (i,assist,choice)not in data
            assert [z[0]for z in trace[:before]]==r['cmds'][:before]
            assert [z[1]for z in trace[:before]]==r['states'][1:1+before]
            assert trace[before][0]==sh.w.click(r['items'][choice]['key'])
            assert trace[-1][0]=='click[buy now]'and trace[-1][3] and len(trace)<=15
            assert not any(z[3]for z in trace[:-1])and 0<=trace[-1][2]<=1
            data[i,assist,choice]=(trace[-1][2],float(trace[-1][2]==1),len(trace))
            n+=1;actions+=len(trace)
        assert proof['server']==dict(n=n,actions=actions,settled=n)
        steps+=actions
    assert len(data)==result['orders']
    file=sh.w.base.PUBLIC.parent/'train_goals.json'
    assert sh.w.load(sh.w.base.SPLIT)['sources'][str(file.relative_to(ROOT))]==sha(file)
    meta=read(file)
    labels=[sh.w.norm(meta[r['id']]['query'])for r in probe];groups=sorted(set(labels))
    assert len(groups)==154
    mult=np.random.default_rng(1159).multinomial(len(groups),[1/len(groups)]*len(groups),size=10000)
    wt=mult[:,[groups.index(t)for t in labels]].astype(float);wt/=wt.sum(1,keepdims=True)
    def effect(z):
        d=wt@z
        return dict(delta=z.mean(0).tolist(),lo=np.percentile(d,2.5,axis=0).tolist(),hi=np.percentile(d,97.5,axis=0).tolist())
    vote=np.array([a.advice(x['goal'],x['items'])for x in probe])
    mats={};matched={};used=set()
    for arm,selection in picks.items():
        for j,view in enumerate(p.VIEWS):
            indices=[(i,j>0,int(c))for i,c in enumerate(selection[:,j])]
            used.update(indices)
            x=mats[arm,view]=np.array([data[k]for k in indices])
            z=result['estimates'][arm+'_'+view]
            assert np.allclose([z['reward'],z['wins']/384,z['cost']],x.mean(0))
            matched[arm+'_'+view]=int(sum(selection[:,j]==vote))
    assert used==set(data)
    left,right,off,on=('direct','inspect','direct','inspect')if study==1159 else('inspect','advice','inspect','advice')
    contrasts={}
    for v in p.VIEWS:
        contrasts[v]=effect(mats[right,v]-mats[left,v])
    interaction=effect((mats[right,on]-mats[left,on])-(mats[right,off]-mats[left,off]))
    print(study,model,len(data),steps,matched)
    for k,x in dict(contrasts,interaction=interaction).items():
        print(k,[[round(t*100,2)for t in x[q][:2]]for q in ('delta','lo','hi')])
    return dict(study=study,model=list(model),source=sha(report),code=sha(Path(__file__)),n=len(probe),groups=len(groups),distinct_orders=len(data),
      actions=steps,views=p.VIEWS,agreements=matched,estimates=result['estimates'],fields=result['fields'],contrast=[right,left],off=off,on=on,
      effects=contrasts,interaction=interaction)
if __name__=='__main__':
    study=int(sys.argv[1]);report=ROOT/'results/program'/str(study)/sys.argv[2]
    result=aggregate(study,report)
    if '--save'in sys.argv:put(report.with_name('paired_'+report.name),result)
