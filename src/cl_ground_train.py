"""One adaptation stage. Blind test scores are collected only once the checkpoint is final."""
from cl_ground import *
from cl_ground_loss import decide,joint
from cl_delta_train import Reader,Pack,now,make_run,restore,meta,torch
import argparse
@torch.no_grad()
def observe(reader,pack):
    reader.net.eval()
    z=torch.cat([reader.logits(x)for x,_ in pack.batches()]).cpu().numpy()
    assert z.shape==(len(pack.rows),4)and np.isfinite(z).all()
    return z
def run(a):
    m,s,k=a.model,a.seed,a.stage
    start=now()
    paths=[__file__,CHECK,
           *[ROOT/'src'/(v+'.py')for v in ('cl_ground','cl_ground_prep','cl_ground_check','cl_ground_loss',
                 'cl_delta','cl_delta_train','cl_memory_rank','cl_dolphin_audit','routes','reload')],
           *[ROOT/'notes'/(v+'.md')for v in ('206_ground_pre','206_duplicates','206_excerpt_fix','206_metrics','206_audit')]]
    f=make_run(runid(m,s,k),a,paths)
    reader=Reader(m,s,f,labels=LABELS,target='full',rank=8,lr=1e-4)
    info=dict(model=m,seed=s,stage=k,proof=sha(CHECK),data=stream(k),scores={},obs={})
    if k in PARENT:
        src=locate(m,s,PARENT[k]);d=fetch(src/'complete.json')
        assert (m,s,PARENT[k])==tuple(d[q]for q in ('model','seed','stage'))
        assert fetch(src/'hashes.json')==fetch(f/'hashes.json')
        assert d['adapter']==sha(src/'adapter/adapter_model.safetensors')
        restore(reader,src,as_initial=True)
        info.update(parent=src.name,parent_sha=sha(src/'complete.json'))
    reader.reset()
    target=stream(k)
    arrays={}
    if target is not None:
        rows=read(s,target)
        p=Pack(reader,rows,batch=8)
        assert p.fp==fetch(CHECK)[str(s)][target]['fp']
        info['train']=p.describe()
        info['check']=reader.verify(reader.encode([rows[0][0]]))
        assert p.describe()['tokens']==fetch(CHECK)[str(s)][target]['count']
        kind=k.removeprefix('twice')if k.startswith('twice')and k!='twice'else k
        if target=='practice':
            assert np.all(p.label==-1)
            lab=np.array([z[7]for z in rows])
            ix=np.array([z[2]for z in rows])
            if kind in ('fixed','votes','guess'):
                # Guess incurs no scoring pass. Seeded guesses are independent of the weights.
                if kind=='guess':z=np.zeros((len(rows),4))
                else:
                    t=now();z=observe(reader,p)
                    info['pre_s']=now()-t;arrays['before']=z
                targets,win=decide(z,ix,lab,kind,s)
                arrays.update(targets=targets,win=win)
                p.y=torch.tensor(targets,device='cuda')
            else:
                assert kind=='joint'
                p.y=torch.tensor(lab,dtype=torch.long,device='cuda')
        else:assert (p.label>=0).all()
        print('ready',k,info['train'],now()-start,flush=True)
        t=now();trace=[]
        for j,(x,y)in enumerate(p.batches(),1):
            trace.append(reader.step(x,y,joint if kind=='joint'else None))
            if j%48==0:print(j,torch.stack(trace[-48:]).mean(0).tolist(),now()-t,flush=True)
        info['train_s']=now()-t
        assert reader.counts['train']==info['train']['tokens']and reader.counts['steps']==len(rows)//8
        tr=torch.stack(trace).cpu().numpy()
        assert np.isfinite(tr).all()
        arrays['curve']=tr
        del p
    else:
        info['train_s']=0.
    reader.save(f/'adapter')
    info['adapter']=sha(f/'adapter/adapter_model.safetensors')
    meta(f/'trained.json',info)
    print('trained',f.name,now()-start,flush=True)
    reader.net.eval()
    t=now()
    for tag in ('dolphin','held','blank'):
        queries=read(s,tag);p=Pack(reader,queries,batch=16)
        assert (p.label==-1).all()
        assert int(p.width.sum())==fetch(CHECK)[str(s)][tag]['count']
        info['obs'][tag]=p.describe()
        arrays[tag]=observe(reader,p)
        del p
        print(tag,arrays[tag].shape,now()-start,flush=True)
    info['eval_s']=now()-t
    np.savez(f/'outputs.npz',**arrays)
    info.update(counts=reader.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20,
            elapsed=now()-start,scores=sha(f/'outputs.npz'))
    meta(f/'complete.json',info)
    print('complete',f.name,info['elapsed'],reader.counts,flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('model',choices=['olmo1','olmo7'])
    cli.add_argument('seed',type=int,choices=SEEDS)
    cli.add_argument('stage',choices=STAGES)
    run(cli.parse_args())
