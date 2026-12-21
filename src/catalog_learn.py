"""Train and rescore one model across held-out database groups with independent resets."""
import argparse,numpy as np,torch
from lmcore import make_run,meta,now,sha,Reader
from catalog_data import ROOT,sources,verified,inputs,sample,readable,public,foldmap
from skill_prior import score

def run(a):
    start=now()
    d=make_run(f'catalog263_{a.tag}_{a.model}_{a.fold}',a,[__file__,ROOT/'notes/263_catalog_pre.md']+
         [ROOT/'src'/f'{k}.py'for k in ('catalog_data','skill_prior','schema_public','skill_nouns')])
    queries,names,spans=inputs(a.fold)
    ordering=np.argsort(list(map(len,queries)),kind='stable')
    flat=[queries[i]for i in ordering]
    restore=np.argsort(ordering)
    r=Reader(a.model,a.seed,d,labels=(' no',' yes'),rank=8,lr=a.lr,target='full')
    r.reset()
    r.check_suffix(flat[::137])
    diff=r.verify(r.encode(flat[:4]))
    raw=score(r,flat,a.batch)
    predictions=dict(base=raw[restore])
    print('questions',len(queries),len(names),round(now()-start,2),flush=True)
    stats=[];losses={};curriculum={}
    for mode in a.modes:
        r.reset()
        before=now()
        with torch.no_grad():
            assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial))
            assert np.max(abs(raw[:a.batch]-score(r,flat[:a.batch],a.batch)))<.02
        bank,visits,hashes=verified(mode,a.fold,a.closed)
        assert not set(names)&{z['db']for z in bank}
        ids=sample(bank,a.steps*a.bs,a.seed,mode=='scramble')
        text=readable(bank,ids)
        assert a.bs%2==0
        targets=torch.arange(a.bs,device='cuda')%2
        losses[mode]=[]
        seconds=0.
        for step in range(a.steps):
            q=text[step*a.bs:(step+1)*a.bs]
            losses[mode].append(r.step(r.encode(q),targets))
            if step+1 in (32,a.steps):
                s=now()
                predictions[mode+'_'+str(step+1)]=score(r,flat,a.batch)[restore]
                seconds+=now()-s
        losses[mode]=torch.stack(losses[mode]).cpu().numpy()
        assert np.isfinite(losses[mode]).all()
        curriculum[mode]=ids
        stat=dict(mode=mode,bank=len(bank),profiles=visits,hashes=hashes,training_q=len(set(r['i']for r in bank)),
             dbs=len(set(r['db']for r in bank)),unique_q=len(set(bank[i]['i']for i,j in ids)),
             log=r.counts.copy(),vram=torch.cuda.max_memory_allocated()/2**20,
             seconds=now()-before,scoring=seconds,loss=float(losses[mode][:,0].mean()))
        stats.append(stat)
        print('fit',mode,len(bank),stat['unique_q'],round(stat['loss'],5),round(stat['seconds'],2),round(seconds,2),int(stat['vram']),flush=True)
        if a.save:
            r.net.save_pretrained(str(d/('lora_'+mode)),safe_serialization=True)
    for name,data in [('logits',predictions),('trajectory',losses),('indices',curriculum)]:
        np.savez(d/(name+'.npz'),**data)
    digests={str(f.relative_to(d)):sha(f)for f in [*d.glob('*.npz'),*d.glob('lora_*/*.safetensors')]}
    meta(d/'complete.json',dict(dbs=names,spans=spans,source=sha(public('questions')),wall=now()-start,inputs=len(queries),gap=diff,stats=stats,outputs=digests))
    print('done',a.model,a.tag,a.fold,round(now()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('fold',type=int,choices=[0,1,2])
    p.add_argument('tag')
    p.add_argument('modes',nargs='+')
    p.add_argument('--seed',type=int,default=263)
    p.add_argument('--steps',type=int,default=96)
    p.add_argument('--bs',type=int,default=24)
    p.add_argument('--batch',type=int,default=104)
    p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--closed',action='store_true')
    p.add_argument('--save',action='store_true')
    run(p.parse_args())
