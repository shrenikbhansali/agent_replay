"""Brute-force checks of the 186 implementation. CPU only."""
from cl_contract import exercises,TYPES,SEEDS,spec,size,fp
from cl_contract_loss import objective,torch
from itertools import product
torch.set_num_threads(1);torch.manual_seed(6)
for s in SEEDS:
    for k in TYPES:
        log,m=exercises(s,k)
        assert fp(log)==spec(s,k)['train']
        if k=='anchor':continue
        for t in (128,213,255):
            y=torch.tensor([x[1]for x in log[t*size(k):(t+1)*size(k)]])
            z=torch.randn((size(k),3),dtype=torch.float64,requires_grad=True)
            book=torch.tensor(m[t-128],dtype=torch.long)
            result=objective(k,book,z,y)
            probs=z.softmax(1)
            ref=-sum(probs[i,y[i]].log()for i in range(len(y))if y[i]>=0)
            for g in range(4):
                p=probs[4*g+1:4*g+4];c=book[g]
                if k=='confidence':
                    ref=ref-(p*p.log()).sum()
                    continue
                values=[]
                for triple in product(range(3),repeat=3):
                    if k=='marginal':allowed=all(v in c[i]for i,v in enumerate(triple))
                    else:allowed=triple in list(zip(*c.tolist()))
                    if allowed:values.append(p[0,triple[0]]*p[1,triple[1]]*p[2,triple[2]])
                if k!='marginal':assert len(values)==4
                ref=ref-sum(values).log()
            ref=ref/len(y)
            g1=torch.autograd.grad(result,z)[0]
            g2=torch.autograd.grad(ref,z)[0]
            assert abs(result.item()-ref.item())<1e-10 and (g1-g2).abs().max()<1e-10
print('verified values and gradients against enumeration for 36 distinct batches')
