"""Score a prefix tree once per input so every branch shares a single conditional distribution."""
import sqlite3,os,sys,itertools,collections,math,functools,time
import prefix723 as raw
from prefix723 import spec,src,Path,ROOT,hx,sha,put,load,t,panel,reader,config,reference
OUT=ROOT/'results/program/730'
def signature(a):
    m,ds,o=[a[z]for z in ('m','ds','o')]
    sig=spec.stamp(m,ds,o)
    for p in (spec.info(m,ds,o),Path(__file__),Path(raw.__file__)):
        sig['files'][str(p.relative_to(ROOT))]=sha(p)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['trie730',a['m'],a['ds'],a['o'],a['v'],j]))
def dest(a):return OUT/a['m']/a['ds']/a['o']/a['v']
def unpack(a,j):
    p=folder(a,j);r=load(p/'sealed.json')
    assert r['job']==j and a==r['config']and r['sig']==signature(a)
    assert r['code']==sha(p/'source.tar.gz')and r['env']==sha(p/'environment.json')and r['data']==sha(p/'scores.json')
    meta=load(p/'environment.json')
    assert meta['model']==load(ROOT/'env'/(a['m']+'.json'))and meta['rank']==8 and meta['target']=='full'and meta['seed']==a['seed']
    return p,r
def access(a):
    p=dest(a)/'checked.json';z=load(p)
    d,r=unpack(a,z['job'])
    assert z['sealed']==sha(d/'sealed.json')and z['source']==r['data']
    return load(d/'scores.json'),sha(p),r
def tree(tails):
    order={():0}
    for seq in tails:
        for k in range(1,len(seq)+1):
            order.setdefault(tuple(seq[:k]),len(order))
    assert len(order)==max(order.values())+1
    return order
def groups(seq,suffix):
    w=len(tree(suffix))-1;g=[]
    for h in sorted(range(len(seq)),key=lambda i:len(seq[i])):
        q=len(seq[h])+w
        if g and ((len(g)+1)*q>11776 or (len(g)+1)*(w+1)>3744 or (len(g)+1)*q*q>24576000):
            yield g;g=[]
        g.append(h)
    if g:yield g
def program(tails,edges):
    import torch
    table=tree(tails)
    keys=list(table)[1:]
    tokens=[k[-1]for k in keys]
    positions=[len(k)-1 for k in keys]
    prev=[table[k[:-1]]for k in keys]
    end=[table[tuple(t)]for t in tails]
    assert len(set(end))==len(tails)
    assert len(set(zip(tokens,prev)))==len(tokens)
    assert not any(k in end and t in edges for k,t in zip(prev,tokens,strict=True))
    # The path includes the node itself. Index 0 is reserved for the last user token.
    paths=[[table[k[:l]]-1 for l in range(1,len(k)+1)]for k in keys]
    for key,path in zip(keys,paths,strict=True):
        assert tuple(tokens[i]for i in path)==key
        assert [positions[i]for i in path]==list(range(len(path)))
        assert [prev[i]for i in path]==[0]+[i+1 for i in path[:-1]]
    def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
    w=len(keys)
    mask=torch.zeros((w,w),dtype=torch.bool)
    for j,x in enumerate(paths):mask[j,x]=True
    sums=mask[[i-1 for i in end]].T.contiguous().float()
    return gpu(tokens),mask.cuda(),gpu(positions),gpu(prev),gpu(end),gpu(edges),sums.cuda()
def pack(batch,layout,pad,prove=False):
    import torch
    tail,allowed,step,prev,end,edges,sums=layout
    b=len(batch);w=len(tail)
    width=max(map(len,batch))+w
    size=torch.as_tensor([len(x)for x in batch],device='cuda').view(b,1)
    i=torch.arange(width,device='cuda').view(1,-1)
    u=i-size
    position=torch.where(u<0,i,step[u.clamp(0,w-1)]+size)
    position.masked_fill_(u>=w,0)
    # Suffix positions attend only to their own prefix and their unique action path.
    # Right padding is never a key for a real query.
    legal=(u[:,None,:]<0)&(i[:,None,:]<=i[:,:,None])
    ids=torch.as_tensor([x+[pad]*(width-len(x))for x in batch],device='cuda')
    off=torch.arange(w,device='cuda')[None,:]+size
    seqno=torch.arange(b,device='cuda')
    ids[seqno[:,None],off]=tail
    legal[seqno[:,None,None],off[:,:,None],off[:,None,:]]=allowed
    mask=torch.zeros(legal.shape,device='cuda',dtype=torch.bfloat16)
    mask.masked_fill_(~legal,torch.finfo(mask.dtype).min)
    select=size-1+torch.arange(w+1,device='cuda')
    if prove:
        for j,x in enumerate(batch):
            n=len(x);y=n+w;check=legal[j,:y,:y]
            assert torch.equal(check.sum(1),position[j,:y]+1)
            assert ids[j,:n].tolist()==x and torch.equal(ids[j,n:y],tail)
            assert torch.all(check[n:,:n])and torch.equal(check[n:,n:],allowed)
            assert not torch.any(legal[j,:y,y:])
    return ids,position,mask[:,None,:,:],select
def compute(r,seq,layout,prove=False):
    import torch
    tail,allowed,step,prev,end,edges,sums=layout
    ids,pos,mask,idx=pack(seq,layout,r.tok.pad_token_id,prove)
    y=r.decoder(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True).last_hidden_state
    x=y[torch.arange(len(seq),device='cuda')[:,None],idx]
    logp=torch.nn.functional.log_softmax(r.net.get_base_model().lm_head(x).float(),dim=-1)
    part=logp[:,prev,tail];sep=logp[:,end[:,None],edges]
    # Disable reduced-precision matmul for this short sum using the FP64 path.
    return ((part.double()@sums.double())+torch.logsumexp(sep.double(),dim=-1)).float()

def test(r,seq,tails,meta,layout):
    import torch
    n=len(seq)
    sample=[0,n//2,n-1,max(range(n),key=lambda j:len(seq[j]))]
    data=[seq[j]for j in sample]
    direct=torch.stack([reference(r,x,tails,meta['edges'])for x in data])
    alt=compute(r,data,layout,True)
    flipped=compute(r,data,program(tails[::-1],meta['edges'])).flip(1)
    lengths=torch.as_tensor(meta['lengths'],device='cuda')+1
    out=[]
    for name,vec in zip(('direct','reversed'),(direct,flipped)):
        diff=(vec-alt).abs()
        nll=diff/lengths
        j=alt.argmax(1);u=vec.argmax(1)
        row=dict(test=name,mean=float(nll.mean()),maximum=float(nll.max()),absolute=float(diff.max()),
                 n=len(sample),checked=vec.numel(),top=int((j==u).sum()))
        out.append(row);print('check',row,flush=True)
        assert row['mean']<.1 and row['maximum']<.65 and torch.isfinite(alt).all()
    return out
def costs(seq,tail,schedule):
    z=len(tree(tail))-1;q=[(len(tr),len(seq[tr[-1]])+z)for tr in schedule]
    assert sorted(sum(schedule,[]))==list(range(len(seq)))
    return dict(calls=len(q),padded=sum(u*v for u,v in q),squares=sum(u*v*v for u,v in q),width=max(v for u,v in q),
       positions=len(seq)*(1+z),n=len(seq),branches=len(seq)*len(tail),packed=sum(map(len,seq))+len(seq)*z)
def run(mode,*args):
    start=time.monotonic();job=os.environ['SLURM_JOB_ID']
    if mode=='score':j=job
    else:assert mode=='verify';j,*args=args
    a=config(*args);m,ds,o,v=args
    sig=signature(a);tok=panel.FixedSize(t.tokenizer(m))
    seq,tail,keys,meta=spec.build(tok,ds,o);tok.check()
    assert load(spec.info(m,ds,o))['meta']==meta
    bins=list(groups(seq,tail));fee=costs(seq,tail,bins)
    if mode=='score':
        import torch
        from schoollm import loadweights
        p=folder(a,j);p.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(p,sig)
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(m,p,a['seed'],a['lr'])
        loadweights(r,ROOT/a['weights']);r.net.eval()
        assert sha(ROOT/a['weights'])==a['source']['sha']
        print('begin',m,ds,o,v,fee,flush=True)
        with torch.inference_mode():
            layout=program(tail,meta['edges'])
            validation=test(r,seq,tail,meta,layout)
            answer=torch.empty((len(seq),len(tail)),dtype=torch.float32,device='cuda')
            for i,block in enumerate(bins,1):
                x=compute(r,[seq[k]for k in block],layout)
                answer[block]=x
                if i%128==0:
                    torch.cuda.synchronize();print('scored',m,ds,o,v,i,len(bins),round(time.monotonic()-start,1),flush=True)
            assert torch.isfinite(answer).all() and answer.max()<=1e-5
            raw=answer.tolist()
        peak=torch.cuda.max_memory_allocated()
        assert signature(a)==sig
        print('sealed',put(p/'sealed.json',dict(job=j,config=a,sig=sig,code=code,env=sha(p/'environment.json'),
                data=put(p/'scores.json',raw),fee=fee,validate=validation,peak=peak,elapsed=time.monotonic()-start)))
    else:
        p,record=unpack(a,j);raw=load(p/'scores.json')
        assert record['fee']==fee and len(raw)==len(seq)==len(keys)
        assert len(record['validate'])==2
        for row in record['validate']:assert row['mean']<.1 and row['maximum']<.65 and row['checked']==4*len(tail)
        assert all(len(q)==len(tail)and all(math.isfinite(u)and u<=1e-5 for u in q)for q in raw)
        mass=[math.fsum(math.exp(x)for x in row)for row in raw]
        assert max(mass)<1.0001,max(mass)
        d=dest(a);d.mkdir(exist_ok=False,parents=True)
        print('verified',put(d/'checked.json',dict(job=j,confirm=job,source=record['data'],sealed=sha(p/'sealed.json'),
                       maximum=max(mass),average=sum(mass)/len(mass),elapsed=time.monotonic()-start)))
        assert access(a)[0]==raw
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])

