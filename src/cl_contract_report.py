"""Check each contract and report with the same strict population as 182."""
from cl_contract import *
from cl_alias import H
from cl_alias_report import path as parent
import cl_reopen_report as common
import argparse
def read(m,s,h,k,base):
    f=locate(m,s,h,k)
    a=load(f/'complete.json')
    assert tuple(a[y]for y in ('model','seed','history','arm'))==(m,s,h,k)
    p=parent(m,s,h,'other')
    assert a['parent']==p.name and a['parent_sha']==sha(p/'complete.json')
    assert all(sha(f/'code'/t)==x for t,x in load(f/'hashes.json').items())
    assert load(p/'hashes.json').items()<=load(f/'hashes.json').items()
    assert a['adapter']==sha(f/'adapter/adapter_model.safetensors')
    assert a['log']==sha(logpath(s))and a['manifest']==sha(PROOF)
    assert a['train']['fp']==spec(s,k)['train']and a['train']['rows']==size(k)*STEPS[-1]
    assert a['books']==spec(s,k)['book']
    assert a['curve']==sha(f/'curve.npy')and a['scores']==sha(f/'scores.npz')
    tr=np.load(f/'curve.npy',allow_pickle=False)
    assert tr.shape==(STEPS[-1],2)and np.isfinite(tr).all()
    assert a['counts']['train']==a['train']['tokens']and a['counts']['steps']==STEPS[-1]
    assert 0<a['counts']['eval']-len(STEPS)*sum(v['tokens']for v in a['eval'].values())<8192
    with np.load(f/'scores.npz',allow_pickle=False)as reader:data=dict(reader)
    result={t:{}for t in STEPS}
    for name,z in base.items():
        assert a['eval'][name]['fp']==load(p/'complete.json')['eval'][name]['fp']
        for t in STEPS:
            v=data.pop(str(t)+'_'+name)
            assert v.shape==z.shape and np.isfinite(v).all()
            result[t][name]=v
    assert not data
    result[0]=base
    return result,dict(model=m,seed=s,h=h,arm=k,run=f.name,last_loss=tr[-32:,0].mean(),seconds=a['total_s'],
                  train_s=a['train_s'],peak=a['peak_mib'],**a['counts'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=['olmo1','olmo7'])
    args=p.parse_args()
    common.STEPS=STEPS
    common.read=read
    common.collect(args.model,TYPES if args.model=='olmo1'else TYPES[:3],suffix='_contract')
