"""Check feasibility, fixed score provenance, targets, prompt order and gradients before training."""
from cl_targets import *
from cl_orderset_loss import objective,torch
from transformers import AutoTokenizer
def inputs(tok,s):
    people=register(s)['old']
    seen=Counter()
    for i,r,options in public(s):
        x,y,u,d,k=r
        assert d==DOMAIN[i%2] and y in [v[0]for v in options]
        if k=='blocked':
            use,=[v for v in options if v[3]]
        else:
            assert all(v[3]for v in options)and k=='dominate'
            use=min(options,key=lambda v:v[1])
            assert use==max(options,key=lambda v:v[2])
        assert y==use[0]
        for h in (0,1):assert y==booking(options,policy(s,h)[u,d])
        seen[u,d,k]+=1
    assert len(seen)==32 and set(seen.values())=={64}
    for b,key in [(0,'local'),(1,'protect')]:
        rows=training(s,0,key);width=16+8*b
        assert len(rows)==N*width
        assert all(training(s,h,k)==rows for h in (0,1)for k in VARIANTS if (k in PROTECTED)==bool(b))
        assert [y for i,y in enumerate(rows)if i%width<16]==base.stream(s)
        assert fp(base.stream(s))==base.proof(s,0,'fixed')['train']
        assert all([r[2]for r in rows[j:j+16:2]]==people for j in range(0,len(rows),width))
        if b:
            for i in range(N):
                extra=rows[i*width+16:(i+1)*width]
                assert Counter(v[-1]for v in extra)=={'blocked':4,'dominate':4}
                assert [v[2]for v in extra]==people
        def enc(v):return tok(v,add_special_tokens=False,return_attention_mask=False).input_ids
        p=[v[0]for v in rows];a=[' '+v[1]for v in rows]
        px=enc(p);ax=enc(a)
        assert [x+y for x,y in zip(px,ax)]==enc([x+y for x,y in zip(p,a)])
        print('verified inputs',s,b,len(rows))
        yield dict(seed=s,protected=b,rows=len(rows),train=fp(rows),corpus=sha(FEED),prompts=fp(p),
                   eval=test_fp(s),encoded=fp([px,ax]),tokens=sum(map(len,px))+sum(map(len,ax)))
def compare():
    torch.manual_seed(202);torch.set_num_threads(1)
    mat=torch.tensor(lookup(),dtype=torch.float64)
    for rep in range(12):
        z=(-8*torch.rand((8,2),dtype=torch.float64)).requires_grad_(True)
        ll=(z[:,1]-z[:,0]).detach().numpy()
        pp=panel_targets('frozen',np.tile(ll,(N,1)))[0]
        v=loss(z.flatten(),torch.tensor(pp))
        target=objective('count',z,mat)
        # Matching local gradients at the same parameters
        assert (torch.autograd.grad(v,z)[0]-torch.autograd.grad(target,z)[0]).abs().max()<1e-11
        for extend in (False,True):
            logp=(-8*torch.rand(24 if extend else 16,dtype=torch.float64)).requires_grad_()
            weight=torch.rand(8,dtype=torch.float64)
            out=loss(logp,weight)
            v=0.
            for y in product(range(2),repeat=8):
                p=np.prod([weight[i].item()if y[i]else 1-weight[i].item()for i in range(8)])
                picked=[2*i+y[i]for i in range(8)]+list(range(16,len(logp)))
                v-=p*logp[picked].mean()
            assert abs(out.item()-v.item())<1e-10
            assert (torch.autograd.grad(out,logp)[0]-torch.autograd.grad(v,logp)[0]).abs().max()<1e-10
    print('verified marginal gradients at frozen start and explicit expectation, 36 cases')
if __name__=='__main__':
    compare()
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
    assert sha(ROOT/'models/olmo7/tokenizer.json')==sha(ROOT/'models/olmo1/tokenizer.json')
    EXPT.mkdir(exist_ok=True)
    rows=[v for s in SEEDS for v in inputs(tok,s)]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF))
