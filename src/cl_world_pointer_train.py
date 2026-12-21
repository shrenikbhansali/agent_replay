"""Open names. Gate new writes on every decoder layer strictly after the index readout."""
from cl_world_pointer import *
from cl_world_report import locate,read
from cl_world_score import short
from cl_open import *
from lmcore import make_run
from cl_retain import parallel
from cl_bind_train import apply_gate
from reload import restore
from safetensors.torch import save_file
import argparse

class Episodes:
    def __init__(self,r,rows,bs):
        self.rows=rows
        views=[represented(q)for q in rows]
        self.prompts=[v['pre']+v['suffix']for v in views]
        pre=encode(r,[v['pre']for v in views])
        ids=encode(r,self.prompts)
        assert all(y[:len(x)]==x for x,y in zip(pre,ids))
        self.prefix=np.array([len(x)-1 for x in pre],dtype=np.int64)
        self.keymask=np.array([bool(v['values'])for v in views])
        self.match=np.zeros((len(views),4),bool)
        for j,(v,q)in enumerate(zip(views,rows)):
            if v['values']:self.match[j]=[b==q['y']for b in v['values']]
        assert all((a=='')is False for a in self.prompts)
        self.pre=torch.tensor(self.prefix,device='cuda')
        self.masks=torch.tensor(self.keymask,device='cuda')
        self.matches=torch.tensor(self.match,device='cuda')
        self.bs=bs
        self.tr=Packed(r,self.prompts,[q['y']for q in rows],bs)if bs else None
    def batches(self):
        for k,x in enumerate(self.tr.data):
            t=slice(self.bs*k,self.bs*(k+1))
            yield x,self.pre[t],self.masks[t],self.matches[t]
def objective(r,ex,part='train',check=False):
    x,pos,vis,hits=ex
    loss,n,z=causal(r,x,part,prefix=pos)
    logp=F.log_softmax(z,-1)
    logparts=torch.cat([logp[:,:1]-loss[:,None],logp[:,1:].masked_fill(~hits,-torch.inf)],1)
    costs=torch.where(vis,-torch.logsumexp(logparts,-1),loss)/n
    if check:
        with torch.no_grad():
            a=z.double().softmax(-1)
            y=a[:,0]*torch.exp(-loss.double())+(a[:,1:]*hits.double()).sum(1)
            b=torch.where(vis,-y.log(),loss.double())/n
            err=float(abs(b-costs.double()).max())
            assert err<1e-4 and torch.isfinite(costs).all()
        return costs.cpu().tolist(),z.cpu().numpy(),err
    return costs.mean()

class Readout:
    """Capture the early address and mask within the same prefill used by generate."""
    def __init__(self,r,ev):
        self.r=r;self.ev=ev;self.saved=[];self.current=None
        self.prehook=r.decoder.register_forward_pre_hook(self.before,with_kwargs=True)
        self.posthook=r.decoder.register_forward_hook(self.after)
    def gate(self,r,j,X,M):
        assert self.current is None
        self.current=self.ev.pre[j:j+len(X)]+(1-M).sum(1)
        self.expected=X.shape
        return []
    def before(self,mod,args,kwargs):
        x=kwargs.get('input_ids')
        if x is None:x=kwargs.get('inputs_embeds')
        if x is None:x=args[0]
        if self.current is not None:
            assert x.shape[:2]==self.expected
            self.r._write_mask=(torch.arange(x.shape[1],device=x.device)[None,:]>self.current[:,None]).unsqueeze(-1)
        else:
            assert x.shape[1]==1
            self.r._write_mask=torch.ones((*x.shape[:2],1),device=x.device,dtype=torch.bool)
    def after(self,mod,args,res):
        if self.current is None:return
        h=res.last_hidden_state
        v=F.linear(h[torch.arange(len(h),device=h.device),self.current].float(),self.r.weights)
        self.saved.append(v.detach());self.current=None
    def finish(self):
        self.prehook.remove();self.posthook.remove()
        assert self.current is None
        return torch.cat(self.saved,0).cpu().numpy()

def evaluate(r,ev):
    g=Readout(r,ev)
    raw,cost=decode(r,ev.prompts,batch=50,limit=20,gate=g.gate)
    z=g.finish()
    assert np.isfinite(z).all()
    assert np.array_equal(z[1::5],z[2::5]),float(abs(z[1::5]-z[2::5]).max())
    raw['default']=raw['words']
    raw['words']=selected(ev.rows,raw['default'],z)
    scores=report(ev.rows,raw['words'])
    return raw,cost,scores,z

def source_check(r,episode):
    # No targets or causal decoder suffix labels enter generation. Verify the early read by retaining a
    # short ordinary batch that will also be evaluated with independent teacher forcing and identical mask.
    r.net.eval()
    with torch.no_grad():
        ans,z,e=objective(r,next(episode.batches()),'eval',True)
        return dict(loss=ans,z=z.tolist(),error=e)

def run(a):
    model,seed,plan=a.model,a.seed,a.plan
    form='direct'
    start=now()
    name=f'wp_{model}_{seed}_{form}_{plan}'
    source=plan=='warm'
    logplan='warm'if source else'other'
    paths=['cl_delta.py','cl_open.py','cl_world.py','cl_world_score.py','cl_world_report.py','cl_open_resolve.py',
           'cl_world_pointer.py','cl_retain.py','cl_bind_train.py','reload.py']
    out=make_run(name,a,[__file__,ROOT/'notes/132_open_pointer_pre.md']+[ROOT/'src'/k for k in paths])
    stats=dict(model=model,seed=seed,plan=plan,form=form,split=fp(split(seed)),source=SHA,eval={})
    meta(out/'split.json',split(seed))
    r=init_lm(model,seed,out)
    if not source:
        prev=locate(model,seed,form,kind='wp');p=read(prev/'complete.json')
        assert p['split']==stats['split']
        assert sha(prev/'adapter/adapter_model.safetensors')==p['adapter']
        assert all(sha(prev/'code'/k)==sha(out/'code'/k)for k in ('cl_open.py','cl_world.py','cl_world_pointer.py','lmcore.py'))
        restore(r,prev,as_initial=True)
        if plan in ('suffix','all'):
            frozen=parallel(r)
            if plan=='suffix':hooks=apply_gate(r)
        stats.update(parent=prev.name,parent_sha=sha(prev/'complete.json'))
    r.reset()
    log=stream(seed,logplan)
    tr=Episodes(r,log,B if source else 2*B)
    ev={c:Episodes(r,test(seed,c),0)for c in COHORTS}
    direct=read(locate(model,seed,form,logplan)/'complete.json')
    assert direct['train']['fp']==fp(log)
    stats['train']=dict(fp=fp(log),**tr.tr.describe())
    print('train',stats['train'],now()-start)
    warm=Episodes(r,study(seed,'warm')[:B],B)
    stats['check']=source_check(r,warm)
    if not source:
        err=max(float(np.max(abs(np.array(p['saved'][k])-np.array(stats['check'][k]))))for k in ('z','loss'))
        print('reload',err)
        stats['reload']=err
        assert err<.3
    start_train=now();log_=[]
    for j,batch in enumerate(tr.batches(),1):
        log_.append(train_step(r,lambda:objective(r,batch)))
        if j==1 or j%96==0:print('step',j,torch.stack(log_[-96:]).mean(0).cpu().tolist(),now()-start)
    assert j==W
    stats['train_s']=now()-start_train
    stats['saved']=source_check(r,warm)
    curve=torch.stack(log_).cpu().numpy()
    assert np.isfinite(curve).all()
    np.save(out/'curve.npy',curve)
    if source:
        r.save(out/'adapter')
        dest=out/'adapter/adapter_model.safetensors'
    else:
        dest=out/'updated.safetensors'
        save_file({n:v.detach().cpu().contiguous()for n,v in r.net.named_parameters()if v.requires_grad},str(dest))
    stats.update(adapter=sha(dest),curve=sha(out/'curve.npy'))
    meta(out/'trained.json',stats)
    for c in COHORTS:
        t=now();rows=ev[c].rows
        raw,cost,sc,z=evaluate(r,ev[c])
        assert fp(rows)==direct['eval'][c]['fp']
        f=out/('probe_'+c+'.json');meta(f,raw)
        g=out/('index_'+c+'.npy');np.save(g,z)
        detail=dict(fp=fp(rows),sha=sha(f),index=sha(g),stats=cost,score=sc,seconds=now()-t,location=locality(rows,z))
        if not source:
            before=np.load(prev/g.name)
            detail.update(change=int((before.argmax(-1)!=z.argmax(-1)).sum()),delta=float(abs(z-before).max()))
            if plan=='suffix':assert detail['delta']<.3,detail['delta']
        stats['eval'][c]=detail
        print('eval',c,short(sc),'changed',detail.get('change'),detail.get('delta'),'truncated',cost['truncated'],now()-start)
        meta(out/('summary_'+c+'.json'),detail)
    stats.update(total_s=now()-start,device=r.device,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(out/'complete.json',stats)
    print('complete',name,stats['total_s'],stats['train_s'],stats['counts'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int)
    p.add_argument('plan',choices=['warm','suffix','all','continue'])
    run(p.parse_args())
