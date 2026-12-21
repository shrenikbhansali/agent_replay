from cl_catalog import *
from cl_delta_train import Pack,Reader,meta,make_run,torch,now,argparse
from cl_address import find,load
from reload import restore

@torch.inference_mode()
def predict(r,text,n,kind,alphabet):
    r.net.eval()
    # No adapter and plain multiple choice for the base instruction checkpoint.
    batch=Pack(r,[(s,0,'','query',kind)for s in text],72)
    t=now()
    if kind=='choice':
        labels=[' '+k for k in string.ascii_uppercase[:alphabet]]
        lab=[r.tok.encode(k,add_special_tokens=False)for k in labels]
        assert all(len(x)==1 for x in lab)
        ids=[x[0]for x in lab]
        assert len(set(ids))==alphabet and ids[:3]==r.ids
        for k,j in zip(labels,ids):
            assert r.tok.encode(text[0]+k,add_special_tokens=False)==r.tok.encode(text[0],add_special_tokens=False)+[j]
        with r.net.disable_adapter():
            wt=r.net.get_output_embeddings().weight[ids].detach().float()
            raw=torch.cat([r.hidden(x)@wt.T for x,y in batch.batches()])
        assert raw.shape==(n,alphabet)
    else:
        raw=torch.cat([r.logits(x)for x,y in batch.batches()]).reshape(n,-1,3)
        if kind in ('soft','agree'):raw=raw[:,0]
    assert torch.isfinite(raw).all()
    prob=softmax(raw.cpu().numpy());stats=dict(**batch.describe(),seconds=now()-t)
    print(kind,'requests',n,'rows',len(text),'seconds',stats['seconds'],'tokens',stats['tokens'])
    return prob,stats

def run(a):
    t=now()
    prev=find(a.ds,a.model,a.seed)
    source=load(prev/'complete.json')
    assert source['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    files=[ROOT/'src'/k for k in ['cl_catalog.py','cl_transport.py','cl_anchor.py','cl_delta.py','cl_delta_train.py','cl_address.py','routes.py','reload.py']]
    out=make_run(f'catteacher_{a.ds}_{a.model}_{a.seed}',a,[__file__]+files+[ROOT/'notes/136_catalog_pre.md'])
    assert all(sha(out/'code'/k)==sha(prev/'code'/k)for k in ('lmcore.py','cl_delta.py','cl_delta_train.py'))
    h=history(a.ds,a.seed);data=prepare(h)
    assert fp(h)==load(find(a.ds,a.model,a.seed,'other',REPLAY)/'complete.json')['train']['fp']
    arr=design_for(data,a.ds,a.seed)
    r=Reader(a.model,a.seed,out,labels=[' A',' B',' C'],target='all',rank=8,lr=1e-4)
    restore(r,prev,as_initial=True)
    r.reset()
    obs={};stats={}
    n,m=arr['order'].shape
    for kind in ('choice','panel','code'):
        obs[kind],stats[kind]=predict(r,prompts(data,arr,kind),n,kind,m)
    choices,diagnostics=infer(data,arr,obs)
    rows=build(data,h,choices,a.ds,a.seed,'consistent')
    for kind,text in consistency_queries(rows).items():
        obs[kind],stats[kind]=predict(r,text,len(rows),kind,m)
    labels=training_targets(rows,obs['soft'],obs['agree'])
    for name in (*BASE,'literal'):
        labels[name]=simple(build(data,h,choices,a.ds,a.seed,name))
    assert set(labels)==set(CAT)-{'oracle'}
    parts=dict(observed=obs,decisions=choices,diagnostics=diagnostics,targets=labels,layout=arr)
    for k,d in parts.items():np.savez(out/(k+'.npz'),**d)
    meta(out/'catalog.json',data)
    meta(out/'examples.json',rows)
    done=dict(ds=a.ds,model=a.model,seed=a.seed,parent=prev.name,parent_hash=sha(prev/'complete.json'),
              catalog=fp(data),log=fp(h),rows=fp(rows),queries=stats,counts=r.counts,
              device=r.device,total_s=now()-t,peak_mib=torch.cuda.max_memory_allocated()/2**20,
              hashes={k:sha(out/(k+'.npz'))for k in parts})
    meta(out/'complete.json',done)
    print('finished',out.name,done['counts'],done['total_s'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds',choices=DSETS);p.add_argument('model');p.add_argument('seed',type=int)
    run(p.parse_args())
