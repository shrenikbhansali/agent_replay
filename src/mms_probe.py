"""No answer fields. Fill a minimal candidate score cache, commit all interventions before grading."""
import argparse,numpy as np,torch
from mms_plan import (source,sender,version,checkpoint,inputs,modules,union,deliver,public,question,write,
        sha,KEYS,VIEWS,read,ROOT)
from skill_prior import get_reader,score
from lmcore import make_run,meta,now
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from safetensors.torch import load_file
def attach(r,path):
    state=load_file(str(path),device='cpu')
    ck=set_peft_model_state_dict(r.net,state)
    assert not ck.unexpected_keys and not any('lora_'in k for k in ck.missing_keys)
    actual=get_peft_model_state_dict(r.net)
    assert state.keys()==actual.keys()and sum(x.numel()for x in state.values())==sum(x.numel()for x in r.params)
    assert all(x.dtype==actual[k].dtype and torch.equal(x,actual[k].cpu())for k,x in state.items())
    r.net.eval()
    print('restored',len(state),sum(x.numel()for x in state.values()),flush=True)
def ask(r,full,queries,batch):
    seq=list(full.values())
    texts=[question(seq[t],i,j)for t,i,j in queries]
    order=np.argsort(list(map(len,texts)),kind='stable')
    out=np.empty(len(texts),np.float32)
    tick=now()
    for lo in range(0,len(order),4096):
        ix=order[lo:lo+4096];s=[texts[i]for i in ix]
        size=batch if len(s[-1])<1150 else max(16,batch//2)
        out[ix]=score(r,s,size)
        print('scored',lo+len(ix),len(order),round(now()-tick,2),flush=True)
    assert np.isfinite(out).all()
    return out.astype(float)
def run(q):
    start=now()
    name=version(q)
    d=make_run(name,q,modules())
    adapter=checkpoint(q)
    full=public(q.which,'full')
    assert len(full)==791 and all(len(b.menu)==33 for b in full.values())
    r=get_reader(q.model,q.seed,d)
    if adapter:attach(r,adapter)
    test=[question(b,i,j)for b in list(full.values())[:2]for i,j in [(0,0),(0,1)]]
    r.check_suffix(test)
    diff=r.verify(r.encode(test[:2]))
    queries=[(k,i,i)for k in range(len(full))for i in range(33)]
    nodes=ask(r,full,queries,q.batch).reshape(len(full),33)
    np.save(d/'nodes.npy',nodes)
    scores0={}
    logs=[]
    # Complete all non-shortlist interventions before computing the first shortlist quantity.
    for view in (VIEWS if adapter is None else ('full',)):
        files=inputs(q,view)
        options,need,p=union(q,full,nodes,view)
        askfor=sorted(need-set(scores0))
        assert all(i!=j for _,i,j in askfor)
        vals=ask(r,full,askfor,q.batch)
        scores0.update(zip(askfor,vals))
        output=deliver(options,p,scores0)
        h=write(d/f'forecasts_{view}.json',output)
        fp=d/f'edges_{view}.npz'
        np.savez(fp,index=np.asarray(askfor,dtype=np.int64).reshape(-1,3),values=vals)
        logs.append(dict(view=view,required=len(need),new=len(askfor),output=h,files=files,edges=sha(fp)))
        print('committed',view,len(output),len(need),len(askfor),h[:16],round(now()-start,2),flush=True)
        del p
    assert r.counts['train']==r.counts['steps']==0
    meta(d/'done.json',dict(name=name,adapter=sha(adapter)if adapter else None,requests=list(full),
         nodes=sha(d/'nodes.npy'),probes=len(queries)+len(scores0),views=logs,readout=diff,
         counts=r.counts,wall=now()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    print('complete',name,len(queries)+len(scores0),r.counts,round(now()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7'])
    p.add_argument('which',choices=KEYS)
    p.add_argument('source',choices=['static','m-draw','h-draw','m-uniform','h-uniform'])
    p.add_argument('tag')
    p.add_argument('--batch',type=int,default=96)
    p.add_argument('--seed',type=int,default=289)
    run(p.parse_args())
