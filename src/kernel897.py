"""Adapter gradient geometry on the released demonstrations at the shared stage-three state."""
import sqlite3,os,sys,time,math
import numpy as np
import fields896 as plan
import one846 as run
from fields896 import ROOT,Path,hx,sha,put,load,panel,t,config
OUT=ROOT/'results/program/897'
H=np.array([[1,1,1,1],[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]],dtype=float)/4
assert np.array_equal(H@H.T,np.eye(4)/4)
def folder(m,j):return ROOT/'runs'/('kernel897_'+m+'_'+j)
def dest(m):return OUT/m
def pins(m):
    q,proof=plan.contract(m);s=q['pins']
    for p in (Path(__file__),Path(run.__file__),plan.path(m)):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    s['proof']=proof
    return s
def feature(gram):
    assert gram.shape==(400,400)and np.isfinite(gram).all()
    # Kernel between examples in each of the four contrast subspaces.
    x=gram.reshape(100,4,100,4)
    masks=np.einsum('hA,iAjB,hB->hij',H,x,H)
    assert np.allclose(masks.sum(0),np.einsum('iaja->ij',x)/4,atol=1e-7,rtol=1e-7)
    return masks
def tests(gram,L,info,ds):
    assert np.isfinite(L).all()and L.shape==(100,4)and L.min()>=0
    assert np.allclose(gram,gram.T,atol=1e-8,rtol=1e-7)
    diag=np.diag(gram)
    assert np.min(diag)>=0
    eig=np.linalg.eigvalsh(gram)
    assert min(eig)>=-max(eig)*1e-6
    sub=feature(gram)
    h=np.array([1,-1,-1,1])/4
    assert np.allclose(sub[3],h@gram.reshape(100,4,100,4).transpose(0,2,1,3)@h,atol=1e-7,rtol=1e-7)
    assert len(info['norms'])==400 and len(info['direct'])==5
    errs=np.abs(np.array(info['norms'])-diag)/np.maximum(1.e-10,diag)
    assert errs.max()<2e-5,errs.max()
    for r in info['direct']:
        assert r['error']<1e-4 and math.isclose(sub[3,r['index'],r['index']],r['square'],rel_tol=.0005,abs_tol=1e-8),r
    assert [r['index']for r in info['direct']]==[0,18,36,72,99]
    assert ds['cost']==info['cost']and info['updates']==0
    return dict(norm_relative_error=float(errs.max()),min_eigenvalue=float(eig.min()),
                max_eigenvalue=float(eig.max()),max_direct=max(z['error']for z in info['direct']),
                zeros=[int(np.sum(np.diag(m)<=1.e-12))for m in sub])
def compute(r,rows,ds):
    import torch
    from schoollm import supervise,verify
    r.net.eval();ps=r.params
    assert all(p.dtype==torch.float32 and p.grad is None for p in ps)and not r.opt.state
    size=sum(x.numel()for x in ps)
    assert len(rows)==400 and size in (6029312,19988480)
    # These rows are retained on device only for the Gram product.
    bank=torch.empty((400,size),dtype=torch.float32,device='cuda')
    def grad(loss):
        out=torch.autograd.grad(loss,ps,create_graph=False,retain_graph=False)
        return torch.cat([a.detach().flatten()for a in out])
    def result(i):return supervise(r,[rows[i]])[0]
    def sqnorm(x):return torch.dot(x.double(),x.double())
    vals=[];norms=[];direct=[];tic=time.monotonic()
    losscheck=verify(r,rows[:4]);assert losscheck<.025
    for i in range(100):
        for j in range(4):
            k=4*i+j
            loss=result(k);vals.append(float(loss.detach()))
            g=grad(loss)
            bank[k].copy_(g)
            norms.append(float(sqnorm(g)))
        if i in (0,18,36,72,99):
            start=4*i
            a,b,c,d=bank[start:start+4]
            h=(a-b-c+d)/4
            v=grad(sum(float(p)*result(start+j)for j,p in enumerate(H[-1])))
            e=float((sqnorm(h-v)/max(sum(norms[-4:])/16,1e-10)).sqrt())
            direct.append(dict(index=i,error=e,square=float(sqnorm(v))))
            print('direct',direct[-1],round(time.monotonic()-tic,2),flush=True)
    assert all(p.grad is None for p in ps)and not r.opt.state
    torch.set_float32_matmul_precision('highest')
    # Reduce small tiles in double so rounding of millions of terms does not hide cancellation.
    prod=torch.zeros((400,400),device='cuda',dtype=torch.float64)
    for b in bank.split(32768,1):
        x=b.double()
        prod.addmm_(x,x.T)
    gram=prod.cpu().numpy()
    info=dict(norms=norms,direct=direct,size=size,cost=ds['cost'],losscheck=losscheck,updates=0,peak=torch.cuda.max_memory_allocated())
    return gram,np.array(vals).reshape(100,4),info
def origin(m,j):
    d=folder(m,j);z=load(d/'sealed.json')
    assert z['pins']==pins(m)and z['job']==j and z['model']==m
    assert z['code']==sha(d/'source.tar.gz')and z['environment']==sha(d/'environment.json')
    assert z['features']==sha(d/'kernel.npz')
    env=load(d/'environment.json');a=config(m)
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(m+'.json'))and env['target']=='full'and env['rank']==8
    assert any(s in env['gpu']for s in ('H100','H200'))
    with np.load(d/'kernel.npz',allow_pickle=False) as f:
        return z,f['gram'],f['loss']
def access(m):
    f=dest(m)/'checked.json';r=load(f)
    z,G,L=origin(m,r['job'])
    assert r['cpu']!=r['job']and r['sealed']==sha(folder(m,r['job'])/'sealed.json')
    return z,G,L,sha(f)
def main(m,j=None):
    sig=pins(m);expected=plan.contract(m)[0]['manifest']
    a=config(m);tic=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if j is None:
        import torch
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        j=job;d=folder(m,j);d.mkdir(parents=True,exist_ok=False)
        code=panel.snapshot(d,sig)
        r=t.actor(m,d,a.seed,a.lr)
        checkpoint=ROOT/sig['parent']['path'];run.match(r,checkpoint)
        rows,ds=plan.materialize(r.tok,m)
        assert ds==expected and sig==pins(m)
        G,L,info=compute(r,rows,ds)
        from safetensors.torch import load_file
        p=load_file(str(checkpoint),device='cpu')
        for k,v in r.net.named_parameters():
            if v.requires_grad:assert torch.equal(p.pop(k),v.detach().cpu())
        assert not p and not r.opt.state
        test=tests(G,L,info,ds)
        np.savez_compressed(d/'kernel.npz',gram=G,loss=L)
        z=dict(job=j,model=m,pins=sig,code=code,environment=sha(d/'environment.json'),tests=test,budget=info,
               features=sha(d/'kernel.npz'),elapsed=time.monotonic()-tic)
        assert sig==pins(m)
        print('sealed',test,put(d/'sealed.json',z),flush=True)
    else:
        z,G,L=origin(m,j)
        tr=panel.FixedSize(t.tokenizer(m));rows,ds=plan.materialize(tr,m);tr.check()
        assert ds==expected and sig==pins(m)
        test=tests(G,L,z['budget'],ds)
        q=dest(m);q.mkdir(exist_ok=False,parents=True)
        assert np.allclose(test['max_direct'],z['tests']['max_direct'])
        print('verified',test,put(q/'checked.json',dict(job=j,cpu=job,tests=test,sealed=sha(folder(m,j)/'sealed.json'))),flush=True)
        assert np.array_equal(access(m)[1],G)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
