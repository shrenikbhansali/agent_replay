"""Two causal readouts per order. No gold or correctness arrays in model process."""
from lmcore import ROOT,make_run,now,meta,seed_all,sha
import grid_paths as gp
import argparse,json,platform
import torch,numpy as np,transformers
from transformers import AutoModelForCausalLM


@torch.inference_mode()
def main(args):
    seed=101
    seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    name=args.model
    big=name.startswith('olmo7')
    count=gp.shards(name)
    assert 0<=args.part<count
    t0=now()
    directory=ROOT/'models'/name
    out=make_run(f'grid_{name}_{args.part}',args,[__file__,gp.__file__,ROOT/'src/grid_tokenize.py'])
    print('run',out)
    info=json.loads((ROOT/'env'/f'{name}.json').read_text())
    for p,v in info['files'].items():assert (directory/p).stat().st_size==v['bytes']
    pins=json.loads((gp.GRID/'manifest.json').read_text())
    for file,z in pins['files'].items():assert sha(gp.GRID/file)==z
    with np.load(gp.GRID/'meta.npz') as z:
        perm=z['perm'];lengths=z['lengths'];prefix=z['prefix'];letters=z['letters']
    seq=np.memmap(gp.GRID/'tokens.i32',dtype='<i4',mode='r')
    ends=np.cumsum(lengths,dtype=np.int64)
    starts=ends-lengths
    assert ends[-1]==len(seq)
    ids=np.arange(args.part,len(perm),count)
    use=np.argsort(lengths[ids],kind='stable')
    batches=[]
    buf=[]
    for i in use:
        if buf and ((len(buf)+1)*lengths[ids[i]]>(24576 if big else 32768) or len(buf)>=256):
            batches.append(np.array(buf))
            buf=[]
        buf.append(i)
    if buf:batches.append(np.array(buf))
    t1=now()
    print('assigned',len(ids),'prompts',len(batches),'batches',lengths[ids].sum(),'tokens')
    base=AutoModelForCausalLM.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,
         weights_only=True,dtype=torch.bfloat16,use_safetensors=name in ('olmo1','olmo7'),
         attn_implementation='sdpa').to('cuda').eval()
    base.config.use_cache=False
    assert base.lm_head.bias is None
    W=base.lm_head.weight.detach().float().contiguous()
    ids_device=torch.as_tensor(letters,device='cuda')
    selected=W[ids_device].contiguous()
    gpu=torch.cuda.get_device_name()
    meta(out/'environment.json',dict(model=info,model_id=name,python=platform.python_version(),
         torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=gpu,
         numpy=np.__version__,seed=seed,input=pins,tokens=letters.tolist(),vocab_size=len(W),
         base='bf16 sdpa',head='float32 full vocabulary and selected',prefix=prefix.tolist(),
         order='displayed positions, ties by displayed letter',offset=args.part,stride=count))
    t2=now()
    print('loaded',gpu,t2-t1,'s',W.shape)
    logits=np.empty((len(ids),2,5),np.float32)
    lm=np.empty((len(ids),2),np.float32)
    top=np.empty((len(ids),2),np.int32)
    def score(batch,check=False):
        ix=ids[batch];lens=lengths[ix]
        size=len(ix)
        a=np.zeros((size,int(lens.max())),dtype=np.int64)
        for j,i in enumerate(ix):
            a[j,:lens[j]]=seq[starts[i]:ends[i]]
        x=torch.as_tensor(a,device='cuda')
        u=torch.arange(size,device='cuda')
        end=torch.as_tensor(lens,device='cuda',dtype=torch.long)-1
        h=base.model(input_ids=x,use_cache=False).last_hidden_state
        feats=torch.stack([h[u,end-len(prefix)],h[u,end]])
        del h
        if check:
            short=base.model(input_ids=x[:,:-len(prefix)],use_cache=False).last_hidden_state
            shift=(short[u,end-len(prefix)]-feats[0]).abs().max().item()
            replay=base.model(input_ids=x,use_cache=False).last_hidden_state
            diff=(torch.stack([replay[u,end-len(prefix)],replay[u,end]])-feats).abs().max().item()
            print('truncated and replay hidden differences',shift,diff)
            assert diff==0
            del short,replay
        Z=feats.float()@W.T
        L=feats.float()@selected.transpose(1,2)
        R=torch.gather(Z,-1,ids_device[:,None,:].expand(-1,size,-1))
        delta=(R-L).abs().max()
        Y=Z.argmax(-1)
        n=torch.as_tensor((perm[ix]>=0).sum(-1),device='cuda')
        mask=(torch.arange(5,device='cuda')[None,:]<n[:,None])
        mass=torch.logsumexp(R.masked_fill(~mask,-float('inf')),-1)-torch.logsumexp(Z,-1)
        logits[batch]=L.transpose(0,1).cpu().numpy()
        top[batch]=Y.T.cpu().numpy()
        lm[batch]=mass.T.cpu().numpy()
        return delta.item(),(shift,diff) if check else None
    padded=0
    maxread=0.
    torch.cuda.reset_peak_memory_stats()
    for j,b in enumerate(batches):
        delta,test=score(b,j==0)
        if test is not None:checks=test
        maxread=max(maxread,delta)
        padded+=int(len(b)*lengths[ids[b]].max())
        if j%100==0 or j+1==len(batches):
            print(j+1,'/',len(batches),padded,round(now()-t2,2),'s',maxread)
    assert np.all(np.isfinite(logits)) and np.all(np.isfinite(lm)) and lm.max()<1e-4
    t3=now()
    dest=out/'pred.npz'
    np.savez_compressed(dest,ix=ids,logits=logits,full_top=top,log_valid=lm)
    result=dict(inputs=len(perm),included=len(ids),batches=len(batches),tokens=int(lengths[ids].sum()),
                padded=padded,peak_mib=torch.cuda.max_memory_allocated()/2**20,prepare_s=t1-t0,
                load_s=t2-t1,score_s=t3-t2,total_s=now()-t0,sha256=sha(dest),vs_full_max=maxread,
                truncate_hidden_max=checks[0],replay_max=checks[1],replay_n=len(batches[0]))
    print(result)
    meta(out/'done.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=gp.NAMES)
    p.add_argument('part',type=int)
    main(p.parse_args())
