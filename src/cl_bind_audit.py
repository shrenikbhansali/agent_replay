"""Check whether numerical differences on duplicate prompts arise at batch boundaries."""
from cl_bind_train import *

@torch.inference_mode()
def read(r,rows,batch):
    r.net.eval()
    p=LogPack(r,rows,batch)
    az=[];ad=[]
    for x,_,_ in p.batches():
        z,d=bind_forward(r,x,'eval')
        az.append(z);ad.append(d)
    z=torch.cat(az).cpu().numpy().reshape(-1,5,5)
    d=torch.cat(ad).cpu().numpy().reshape(-1,5,3)
    val=p.payload.cpu().numpy().reshape(-1,5,4)
    g=p.y.cpu().numpy().reshape(-1,5)
    mask=(np.arange(len(z))*5+1)%batch==batch-1
    dz=abs(z[:,1]-z[:,2]).max(-1);dd=abs(d[:,1]-d[:,2]).max(-1)
    errors=(dz>0)|(dd>0)
    outside=errors&~mask
    assert np.array_equal(p.x[1::5].cpu().numpy(),p.x[2::5].cpu().numpy())
    a=scores(softmax(z),softmax(d),val)['primary']
    return dict(batch=batch,boundaries=int(mask.sum()),discrepancies=int(errors.sum()),outside=int(outside.sum()),
            dz=float(dz.max()),dd=float(dd.max()),F=metrics(a,g)['F']),a.argmax(-1)
def run():
    args=argparse.Namespace(ds='clinc',model='olmo1',seed=11)
    out=make_run('auditbind',args,[__file__]+[ROOT/p for p in ['src/cl_delta.py','src/cl_bind_train.py','src/cl_bind.py','notes/127_bind_check.md']])
    prev=find(args.ds,args.model,args.seed,prefix='bind')
    r=Reader(args.model,args.seed,out,labels=TOKENS,target='all',rank=8,lr=1e-4)
    r.reset()
    train=LogPack(r,stream(args.ds,args.seed,'warm',0),B)
    assert train.describe()==load(prev/'complete.json')['train']
    # Replay the same extra efficacy check as the parent.
    with torch.no_grad():
        r.net.eval()
        x,v,y=next(train.batches())
        z,d=bind_forward(r,x,'eval')
        loss_scores(z,d,v,y)
    log=[];reports=[]
    for i,(x,v,y)in enumerate(train.batches(),1):
        r.net.train();r.opt.zero_grad(set_to_none=True)
        z,d=bind_forward(r,x,'train')
        loss=loss_scores(z,d,v,y).mean()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
        r.opt.step();r.counts['steps']+=1
        log.append(torch.stack([loss.detach(),norm.detach()]))
        if i==N//2:break
    diff=abs(torch.stack(log).cpu().numpy()-np.load(prev/'curve.npy')[:i])
    print('curve prefix',i,'max',diff.max())
    for step in [N//2,N]:
        if step==N:restore(r,prev)
        for c in COHORTS:
            rows=probes(args.ds,args.seed,c)
            a,pa=read(r,rows,64);b,pb=read(r,rows,65)
            q=dict(step=step,c=c,original=a,grouped=b,actions=int((pa!=pb).sum()))
            if step==N:
                with np.load(prev/f'probe_{N}_{c}.npz')as f:q['saved_delta']=int((pb!=f['logits'].argmax(-1)).sum())
            print(q);reports.append(q)
    meta(out/'complete.json',dict(reference=prev.name,prefix=float(diff.max()),reports=reports))
    assert all(x['original']['outside']==x['grouped']['discrepancies']==0 for x in reports)
if __name__=='__main__':run()
