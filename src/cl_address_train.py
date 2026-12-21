"""Read a retained OLMo adapter with synthetic addresses. Do not look at any test label in the read operation."""
from cl_address import *
from cl_delta import probes,COHORTS
from cl_delta_train import Pack
from lmcore import make_run,Reader,now,meta
from reload import restore
import torch,argparse
@torch.inference_mode()
def prepare(rows,r):
    # Identify positions with a tokenizer-difference test. Then check each individual token substitution.
    text=[v[0]for j,v in enumerate(rows)if j%5]
    vals=np.array([inspect_prompt(t)[2]for t in text],dtype=np.int8)
    assert vals.shape==(len(text),4)
    p=Pack(r,[(t,0,'','live','masked') for t in text],128)
    order=[]
    x=p.x.cpu().numpy()
    word=np.asarray(r.ids)
    for symbol in range(3):
        y=[substitute(inspect_prompt(t),[symbol]*4) for t in text]
        seq=r.tok(y,padding=False,add_special_tokens=False,return_attention_mask=False).input_ids
        assert all(len(a)==w for a,w in zip(seq,p.width))
        changed=[np.flatnonzero(x[i,:len(a)]!=a)for i,a in enumerate(seq)]
        if not symbol:order=[set(a)for a in changed]
        for i,b in enumerate(changed):
            assert all(seq[i][j]==word[symbol]for j in b)
            order[i].update(b)
    pos=np.array([sorted(o)for o in order])
    assert pos.shape==vals.shape and np.array_equal(x[np.arange(len(x))[:,None],pos],word[vals])
    matrices={}
    for kind in names:
        if kind in DESIGN:mat=np.broadcast_to(DESIGN[kind],(len(text),*DESIGN[kind].shape)).copy()
        elif kind=='cycle':mat=(DESIGN['constant'][None]+vals[:,None])%3
        else:mat=np.stack([codes(t,kind)[2]for t in text])
        assert mat.shape[::2]==(len(text),4)
        # Independent full retokenization on a deterministic systematic sample for every variant.
        g=range(0,len(text),137)
        checktext=[substitute(inspect_prompt(text[i]),v)for i in g for v in mat[i]]
        checkseq=r.tok(checktext,padding=False,add_special_tokens=False,return_attention_mask=False).input_ids
        k=0
        for i in g:
            for v in mat[i]:
                a=x[i,:p.width[i]].copy();a[pos[i]]=word[v]
                assert np.array_equal(checkseq[k],a)
                k+=1
        matrices[kind]=mat
    return p,torch.as_tensor(pos,device='cuda'),vals,matrices

@torch.inference_mode()
def run(r,p,pos,mat):
    data=torch.as_tensor(mat,device='cuda',dtype=torch.long)
    word=torch.as_tensor(r.ids,device='cuda')
    v=word[data].transpose(0,1).contiguous()
    outputs=[];steps=[]
    r.net.eval()
    for j in range(len(v)):
        a=[]
        for i,((batch,last,cnt),_)in enumerate(p.batches()):
            s=slice(i*p.batch,(i+1)*p.batch)
            new=batch.scatter(1,pos[s],v[j,s])
            a.append(r.logits((new,last,cnt)))
        outputs.append(torch.cat(a))
    return torch.stack(outputs,1).cpu().numpy()

def experiment(args):
    start=now()
    prev=find(args.ds,args.model,args.seed)
    dst=make_run(f'address_{args.ds}_{args.model}_{args.seed}_warm_0',args,[__file__,ROOT/'src/cl_delta_train.py',
        ROOT/'src/cl_address.py',ROOT/'src/reload.py',ROOT/'src/cl_delta.py',ROOT/'src/routes.py',ROOT/'notes/124_addresses_pre.md'])
    r=Reader(args.model,args.seed,dst,labels=[' A',' B',' C'],target='all',rank=8)
    parent=load(prev/'complete.json')
    assert parent['adapter']==sha(prev/'adapter/adapter_model.safetensors')
    assert all(sha(dst/'code'/p)==sha(prev/'code'/p)for p in ('cl_delta.py','lmcore.py'))
    r.reset();restore(r,prev)
    d=dict(parent=prev.name,parent_sha=sha(prev/'complete.json'),gpu=r.device,setup=r.setup,file={},cost={})
    for side in COHORTS:
        rows=probes(args.ds,args.seed,side)
        assert fp(rows)==parent['test'][side]['fp']
        p,pos,vals,tables_=prepare(rows,r)
        record=dict(values=vals)
        print('encoded',side,now()-start)
        for k,m in tables_.items():
            b0=r.counts.copy()
            t=now()
            logits=run(r,p,pos,m)
            dt=now()-t
            assert np.isfinite(logits).all()
            # Matched live panels differ at the applicable payload only, canonicalized independently.
            if k!='cycle':
                assert np.array_equal(m[::4],m[1::4])
                diff=abs(logits[::4]-logits[1::4])
                assert diff.max()<1e-3,diff.max()
            record['m_'+k]=m
            record['z_'+k]=logits
            d['cost'][side+'_'+k]=dict(seconds=dt,tokens=r.counts['eval']-b0['eval'],padded=r.counts['eval_padded']-b0['eval_padded'],
                                 docs=len(m)*m.shape[1],depth=int(m.shape[1]))
            print(side,k,logits.shape,round(dt,2),round(now()-start,2))
        path=dst/(side+'.npz')
        np.savez(path,**record)
        d['file'][side]=sha(path)
    d.update(peak_mib=torch.cuda.max_memory_allocated()/2**20,total_s=now()-start,counts=r.counts)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['total_s'],r.counts)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('ds');p.add_argument('model');p.add_argument('seed',type=int)
    experiment(p.parse_args())

