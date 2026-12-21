"""327. Readout basis for the public observation at each available decision. Only training and development contexts."""
from editpath import code,inputs,prompts,encode,ROOT,read,sha,source,checkfile
from collections import defaultdict
from types import SimpleNamespace
from pathlib import Path
import sys,os,time,numpy as np
def files():return code()+[ROOT/'src'/'weights327.py',ROOT/'notes'/'327_readout_pre.md']
def name(m):return 'basis327_'+m
def located(m):
    d,=[p for p in (ROOT/'runs').glob(name(m)+'_*')if(p/'done.json').exists()]
    return d
def public():
    w,A,_,dev=inputs('A')
    B=source('B')
    assert len(A)==len(B)==3000 and not set(A)&set(B) and not set(B)&set(dev.uids)
    ids={k:[u for u in t if w.menu(u)]for k,t in zip('AB',[A,B])}
    ids['dev']=dev.uids
    assert list(map(len,ids.values()))==[2999,3000,678]
    return w,dev,ids
def subbatch(r,x):
    groups=defaultdict(list)
    parts=r.tok(x,add_special_tokens=False,padding=False)['input_ids']
    for i,t in enumerate(parts):
        size=64*((len(t)+63)//64)
        assert 0<len(t)<=size<=r.net.config.max_position_embeddings
        groups[size].append(i)
    import torch
    for size,rows in sorted(groups.items()):
        cap=min(48,max(8,(12288//size)//8*8))
        for j in range(0,len(rows),cap):
            ix=rows[j:j+cap]
            buf=np.full((cap,size),r.tok.pad_token_id,np.int64);last=np.zeros(cap,np.int64)
            for l,i in enumerate(ix):
                a=parts[i];buf[l,:len(a)]=a;last[l]=len(a)-1
            yield ix,(torch.from_numpy(buf).cuda(),torch.from_numpy(last).cuda(),int(sum(len(parts[i])for i in ix)))
def collect(r,x):
    import torch
    from torch.nn.functional import linear
    d=r.net.config.hidden_size
    a=torch.empty((len(x),d),dtype=torch.float32,device='cuda')
    b=torch.empty(len(x),dtype=torch.float32,device='cuda')
    with torch.inference_mode():
        r.net.eval();used=np.zeros(len(x),int)
        for ix,batch in subbatch(r,x):
            z=r.hidden(batch)
            assert z.shape==(len(batch[0]),d)
            score=linear(z,r.weights)
            a[ix]=z[:len(ix)]
            b[ix]=score[:len(ix),1]-score[:len(ix),0]
            used[ix]+=1
        assert np.all(used==1)and torch.isfinite(a).all()and torch.isfinite(b).all()
    return a.cpu().numpy().reshape(-1,2,4,d),b.cpu().numpy().reshape(-1,2,4)
def run(m):
    from skill_prior import get_reader
    from lmcore import make_run,now,meta
    import torch
    torch.use_deterministic_algorithms(True)
    tic=now()
    dst=make_run(name(m),SimpleNamespace(size=m),files())
    w,dev,ids=public()
    r=get_reader('olmo'+m,319,dst)
    probe=prompts(w,ids['A'][:2])
    r.check_suffix(probe)
    error=r.verify(r.encode([probe[0],probe[-1]]))
    r.reset();r.net.eval()
    h={};call=[];sigs={}
    def save(k,x):
        f=dst/(k+'.npy')
        np.save(f,x);h[k]=sha(f)
    save('weights',r.weights.detach().cpu().numpy())
    for k,us in ids.items():
        start=now()
        texts=prompts(dev if k=='dev'else w,us)
        sigs[k]=encode(texts)
        old=dict(r.counts)
        hidden,raw=collect(r,texts)
        save('Z'+k,raw);save('H'+k,hidden)
        cost=dict(key=k,n=len(us),calls=len(texts),wall=now()-start,**{k:v-old[k]for k,v in r.counts.items()})
        call.append(cost)
        print('collected',m,k,hidden.shape,cost,round(now()-tic,2),flush=True)
    assert r.counts['train']==0 and r.counts['steps']==0 and sum(z['eval']for z in call)==r.counts['eval']
    data=dict(size=m,ids=ids,tokens=r.ids,strings=r.labels,hashes=h,signature=sigs,charge=call,counts=r.counts,
        model=sha(ROOT/'env'/('olmo'+m+'.json')),readout=error,wall=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'done.json',data)
    print('complete',m,sigs,round(data['wall'],2),round(data['peak']),flush=True)
def manifest(m):
    d=located(m);v=read(d/'done.json');checks=read(d/'hashes.json')
    for p in files():assert checks[p.name]==sha(p)==sha(d/'code'/p.name)
    assert v['size']==m and v['model']==sha(ROOT/'env'/('olmo'+m+'.json'))
    assert v['strings']==[' no',' yes'] and v['readout']<.2 and len(v['hashes'])==7
    return d,v
def load(d,v,k):
    file=d/(k+'.npy')
    assert v['hashes'][k]==sha(file)
    return np.load(file,mmap_mode='r',allow_pickle=False)
def audit(m):
    from inspect_audit import locate
    w,dev,ids=public()
    d,v=manifest(m);assert ids==v['ids']
    wt=load(d,v,'weights').astype(float)
    reports={}
    for k,us in ids.items():
        assert v['signature'][k]==encode(prompts(dev if k=='dev'else w,us))
        hidden=load(d,v,'H'+k);raw=load(d,v,'Z'+k)
        assert hidden.shape==raw.shape+(wt.shape[1],)and raw.shape==(len(us),2,4)
        assert np.isfinite(raw).all() and np.isfinite(hidden).all()
        gap=max(np.max(abs(t.astype(float)@(wt[1]-wt[0])-r))for t,r in zip(np.array_split(hidden,32),np.array_split(raw,32)))
        assert gap<.001,(m,k,gap)
        common=0;maxdiff=None
        if k in 'AB' and m in ('1','7'):
            job=str(7802118+int(k=='B')+2*int(m=='7'))
            train=locate(job);q=read(train/'done.json')
            assert q['train']['ids']==source(k)
            a=checkfile(train/'arrive0.npy',q['files']['arrive0'])
            common=a.size
            maxdiff=float(abs(raw[:len(a)]-a).max())
            assert maxdiff==0.,(m,k,maxdiff)
        reports[k]=dict(checked=int(raw.size),gap=float(gap),common=common,earlier=maxdiff)
        print('verified',d.name,k,reports[k],flush=True)
    sig=dict(job=os.environ['SLURM_JOB_ID'],done=sha(d/'done.json'),code=sha(Path(__file__)),reports=reports)
    p=d/'verified.json';assert not p.exists()
    p.write_text(__import__('json').dumps(sig,indent=1))
    print('certified',m,sha(p),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        for m in sys.argv[2:]:audit(m)
    else:run(sys.argv[1])

