"""Two-response decision with a changing profile. No external generation service used."""
from cl_horizon import *
from cl_delta_train import Pack,Reader,restore,now,make_run,torch,meta,argparse
import json
from torch.nn import functional as F
def read_log(p):return json.loads(p.read_text())
def locate(m,s,k):
    path,=ROOT.glob(f'runs/personal_{m}_{s}_{k}_*/complete.json')
    return path.parent
def chat(r,t):
    prompt=r.tok.apply_chat_template([dict(role='user',content=t)],tokenize=False,add_generation_prompt=True)
    assert t in prompt and '<|assistant|>'in prompt
    return prompt+'Answer:'
def means(scores):return {k:{name:float(v.mean())for name,v in u.items()}for k,u in scores.items()}
@torch.inference_mode()
def probe(r,rows,out,tag,start):
    r.net.eval()
    if tag=='oracle':rows=[(chat(r,x[0]),*x[1:])for x in rows]
    start_eval=now()
    n=3 if tag=='oracle'else 5
    # Stable length bucketing for inference, preserving row identities.
    order=np.argsort(np.array([len(x[0].encode())for x in rows]),kind='stable')
    p=Pack(r,[rows[i]for i in order],batch=24 if r.name!='olmo1'else 40)
    logits=torch.cat([r.logits(x)for x,_ in p.batches()]).cpu().numpy()[np.argsort(order)]
    assert np.isfinite(logits).all()
    logits=logits.reshape(-1,2,n,2)
    actions=np.array([x[1]for x in rows]).reshape(-1,2,n)
    assert np.array_equal(p.label[np.argsort(order)].reshape(-1,2,n),actions)
    uid=np.array([x[2]for x in rows[::2*n]])
    fn=evaluate_oracle if tag=='oracle'else decisions
    report=means(fn(logits,actions))
    dest=out/(tag+'.npz')
    np.savez(dest,logits=logits,actions=actions,uid=uid)
    print(tag,len(uid),p.describe()['max_length'],{k:round(100*x,1)for k,x in report['sym'].items()if k in ('F','R','ordinary','all5','balanced','old','new')},round(now()-start,2),flush=True)
    return dict(fp=fp(rows),raw=sha(dest),eval_s=now()-start_eval,data=p.describe(),scores=report)
def update(r,batch,y,micro):
    r.net.train()
    r.opt.zero_grad(set_to_none=True)
    x,last,_=batch
    assert len(y)%micro==0
    losses=[]
    for j in range(0,len(y),micro):
        m=slice(j,j+micro)
        # Every slice uses the same padded width. The final-token positions recover the actual count.
        count=int(last[m].sum().item())+micro
        z=r.logits((x[m],last[m],count),'train')
        loss=F.cross_entropy(z,y[m],reduction='sum')/len(y)
        loss.backward()
        losses.append(loss.detach())
    norm=torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True)
    r.opt.step();r.counts['steps']+=1
    return torch.stack((torch.stack(losses).sum(),norm.detach()))
def finish(out,r,start,stats):
    stats.update(counts=r.counts,total_s=now()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',stats)
    print('complete',out.name,stats['total_s'],r.counts,flush=True)
def run(a):
    t0=now();m,s,k=a.model,a.seed,a.method
    code=[ROOT/p for p in ('src/cl_horizon.py','src/cl_horizon_scan.py','src/cl_horizon_count.py','src/cl_delta.py','src/cl_delta_train.py',
                          'src/reload.py','src/routes.py','notes/145_horizon_pre.md','notes/145_horizon_audit.md')]
    out=make_run(f'personal_{m}_{s}_{k}',a,[__file__]+code)
    units,counts=pool()
    stats=dict(model=m,method=k,seed=s,population=fp(units),counts_support=counts,source=HASH,tests={})
    r=Reader(m,s,out,labels=[' A',' B'],target='all',rank=8,lr=1e-4)
    if k=='oracle':
        r.reset();stats['tests']['oracle']=probe(r,oracle(),out,'oracle',t0)
        assert r.counts['train']==0
        return finish(out,r,t0,stats)
    stats['split']=fp(partition(s))
    if k!='warm':
        prev=locate(m,s,'warm')
        parent=read_log(prev/'complete.json')
        assert stats['split']==parent['split']and sha(prev/'adapter/adapter_model.safetensors')==parent['adapter']
        assert read_log(out/'hashes.json')==read_log(prev/'hashes.json')
        restore(r,prev,as_initial=True)
        stats.update(parent=prev.name,parent_hash=sha(prev/'complete.json'))
    r.reset()
    logs=stream(s,k);b=B if k=='warm'else B*2
    tr=Pack(r,logs,b)
    stats['train']=tr.describe()
    micro=8 if m=='olmo1'else 4
    stats['micro']=micro
    print('train',stats['train'],'time',now()-t0,flush=True)
    with torch.no_grad():
        r.net.eval()
        warm=Pack(r,stream(s,'warm')[:B],B)
        x=next(warm.batches())[0]
        if k=='warm':stats['check']=r.verify(x)
        else:
            gap=np.max(abs(r.logits(x).cpu().numpy()-np.array(parent['check_logits'])))
            assert gap<.3,gap
            print('reload',float(gap));stats['reload']=float(gap)
    start=now()
    trace=[]
    for j,(inputs,y)in enumerate(tr.batches(),1):
        trace.append(update(r,inputs,y,micro))
        if j==1 or j%64==0:
            print(j,torch.stack(trace[-64:]).mean(0).cpu().tolist(),now()-start,flush=True)
    curve=torch.stack(trace).cpu().numpy()
    assert np.isfinite(curve).all() and j==T and r.counts['steps']==T
    assert r.counts['train']==stats['train']['tokens']
    stats['train_s']=now()-start
    r.net.eval()
    with torch.no_grad():stats['check_logits']=r.logits(x).cpu().tolist()
    np.save(out/'curve.npy',curve)
    r.save(out/'adapter')
    stats.update(curve=sha(out/'curve.npy'),adapter=sha(out/'adapter/adapter_model.safetensors'))
    meta(out/'trained.json',stats)
    for c,v in product(COHORTS,('first','extra')):
        name=c+'_'+v
        d=probe(r,test(s,c,v),out,name,t0)
        if k!='warm':assert d['fp']==parent['tests'][name]['fp']
        stats['tests'][name]=d
    finish(out,r,t0,stats)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int);p.add_argument('method',choices=('oracle','warm',*ARMS))
    run(p.parse_args())
