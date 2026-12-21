"""Verify implicit constraints, absence of old demand, tokens, and gradients vs enumeration."""
from cl_orderset import *
from cl_orderset_loss import objective,torch
from transformers import AutoTokenizer
def check(tok,s):
    log=stream(s);book=lookup();assert len(log)==TOTAL*N and len(book)==70
    assert len({frozenset(z.nonzero()[0])for z in book})==70
    assert (book.sum(1)==4).all()and (book.sum(0)==35).all()
    assert all(training(s,h,k)==log for h in (0,1) for k in VARIANTS)
    assert all(set(x).isdisjoint(fresh(s)) for x in split(s).values())
    assert (permuted(s).sum(1)==4).all()
    seen=Counter()
    for i,(ds,city,opts,flip)in enumerate(agenda(s)):
        assert ds==DOMAIN[i%2]and city in fresh(s)
        seen[ds,city,opts]+=flip+1
        people=register(s)['old'];assert len(people)==8
        for j,u in enumerate(people):
            a,b=log[i*16+j*2:i*16+j*2+2]
            assert a[0]==b[0]==prompt(u,ds,city,opts[::-1]if flip else opts)
            assert a[1]!=b[1]and (a[1],b[1])==(opts[0][0],opts[1][0])
            assert a[0].splitlines()[1]=='Traveler: '+u
        # Only the audit sees private choices.
        labels=np.array([[int(booking(opts,policy(s,h)[u,ds])==opts[1][0])for u in people]for h in (0,1)])
        assert (labels.sum(0)==1).all()and (labels.sum(1)==4).all()
        assert all((book==v).all(1).sum()==1 for v in labels)
    assert len(seen)==128 and set(seen.values())=={3}
    def enc(t):return tok(t,add_special_tokens=False,return_attention_mask=False).input_ids
    q=[t[0]for t in log];a=[' '+t[1]for t in log]
    assert [x+y for x,y in zip(enc(q),enc(a))]==enc([x+y for x,y in zip(q,a)])
    print('inputs',s,len(set(q)),len(seen),flush=True)
    return dict(seed=s,rows=len(log),corpus=sha(FEED),train=fp(log),prompts=fp(q),eval=test_fp(s),
                book=fp(book.tolist()),exchange=fp(permuted(s).tolist()),candidate=fp(a))
def test():
    torch.manual_seed(1);torch.set_num_threads(1)
    mat=torch.tensor(lookup(),dtype=torch.float64)
    for rep in range(4):
        z=(-20*torch.rand((8,2),dtype=torch.float64)).requires_grad_(True)
        for k in VARIANTS:
            y=mat[rep].long()
            v=objective(k,z,mat,y)
            values=[]
            for w in product(range(2),repeat=8):
                if k=='count'and sum(w)!=4:continue
                if k in ('fixed','exchange')and list(w)!=y.tolist():continue
                values.append(z[range(8),list(w)].sum())
            ref=-torch.stack(values).logsumexp(0)/8
            assert abs(ref.item()-v.item())<1e-11
            g=torch.autograd.grad(v,z)[0];r=torch.autograd.grad(ref,z)[0]
            assert (g-r).abs().max()<1e-10
            if k=='count':
                plus=objective(k,z+torch.tensor([999.,-99.]),mat)
                assert (torch.autograd.grad(plus,z)[0]-g).abs().max()<1e-10
    print('all gradient and value checks passed')
if __name__=='__main__':
    test()
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/olmo7'),local_files_only=True,trust_remote_code=False)
    assert sha(ROOT/'models/olmo1/tokenizer.json')==sha(ROOT/'models/olmo7/tokenizer.json')
    rows=[check(tok,s)for s in SEEDS]
    with PROOF.open('w')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('verified',sha(PROOF))
