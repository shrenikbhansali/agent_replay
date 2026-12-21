"""Train and predict key activations without opening any gameplay records except bootstrap wins."""
from board478 import ROOT,OUT,DOC,SEEDS,MODES,LETTERS,load,read,write,sha,training,batches,test,sources,NS,Path,os,sys
from schoollm import adjust,save
import numpy as np
def files():
    return sources()+[Path(__file__),DOC,ROOT/'src/schoollm.py',ROOT/'src/lmcore.py',ROOT/'env/olmo7.json']
def args(k,v):
    k=int(k)
    assert k in SEEDS and v in list(MODES)+(['B']if k==4781 else[])
    return NS(k=k,v=v,lr=5e-5,batch=12,eval_batch=72,labels=list(LETTERS),model='olmo7',rank=8)
def name(a):return f'dispatch478_{a.k}_{a.v}'
def ordered(tr,doc):
    from sql_write import show
    q,_=test(doc)
    return [(k,show(tr,text))for k,text in q]
def run(k,v):
    import torch
    from lmcore import make_run,meta,Reader,now
    from sql_write import show
    torch.backends.cuda.enable_cudnn_sdp(False);torch.set_num_threads(3)
    a=args(k,v);doc=load();start=now()
    d=make_run(name(a),a,files());r=Reader(a.model,a.k,d,labels=a.labels,target='full',rank=a.rank,lr=a.lr)
    r.reset()
    batch=ordered(r.tok,doc)
    data=[] if v=='B'else [(show(r.tok,x),y)for x,y in training(doc,v)]
    steps=batches(a.k,len(data))
    assert len(steps)==(0 if v=='B'else 69)
    probe=[t for x,t in batch[:3]]
    r.check_suffix(probe);check=r.encode(probe)
    z=dict(job=os.environ['SLURM_JOB_ID'],board=sha(DOC),before=r.verify(check),setup=now()-start)
    rec=[]
    for j,ix in enumerate(steps):
        x,y=zip(*(data[o]for o in ix))
        lr=adjust(j,len(steps),a.lr)
        for g in r.opt.param_groups:g['lr']=lr
        b=r.encode(x)
        loss,grad=r.step(b,torch.tensor(y,device='cuda')).tolist()
        rec.append(dict(input=b[2],padded=b[0].numel(),lr=lr,loss=loss,grad=grad))
        if j%15==0 or j+1==len(steps):print('train',v,j+1,loss,grad,round(now()-start,1),flush=True)
    z.update(after=r.verify(check),adapter=save(r,d/'adapter.safetensors')if steps else None,
          trace=write(d/'train.json',dict(steps=steps,trace=rec)),train=now()-start)
    r.opt.zero_grad(set_to_none=True)
    meta(d/'trained.json',z)
    z['train_counts']=dict(r.counts)
    scores=[]
    r.net.eval()
    with torch.inference_mode():
        for j in range(0,len(batch),a.eval_batch):
            x=batch[j:j+a.eval_batch];enc=r.encode([t for uid,t in x])
            logits=r.logits(enc)
            assert torch.isfinite(logits).all()
            for (uid,t),y in zip(x,logits.tolist()):scores.append([uid,y])
            if j%(a.eval_batch*50)==0:print('choices',len(scores),round(now()-start,1),flush=True)
    z.update(answers=write(d/'actions.json',scores),elapsed=now()-start,counts=dict(r.counts),peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',z)
    print('done',z,flush=True)
if __name__=='__main__':run(*sys.argv[1:])
