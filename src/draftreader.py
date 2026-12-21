"""350. Public verifier readout and online readout training features."""
from drafts import ROOT,HOME,read,write,sha,public,plain,hashed
from draftcheck import choices,codes
from draftexec import observations,paths
from types import SimpleNamespace
import numpy as np,sys,time,json
def message(q,schema,query,r,c):
    return ('Does this SQL query answer the question correctly? Consider the tables, filters, grouping, selected columns and order. Answer yes or no.\n'
        'Tables:\n'+schema+'\nQuestion: '+q+'\nQuery: '+query+
        '\nObserved result: '+str(r)+' rows'+(' and '+str(c)+' columns'if r else '')+'.\nAnswer:')
def render(v,x,o):
    text={};row={}
    for u,w in v['work'].items():
        names=plain(v['fields'][w['db']]['tables'])
        out=[]
        for key,(status,t,r,c)in zip(w['actions'],o[u]['meta']):
            if status!='ok':out.append(None);continue
            query=x[key]['sql']
            s=message(w['q'],names,query,r,c);k=hashed(s)
            out.append(k)
            if k in text:assert text[k]==s
            else:text[k]=s
        row[u]=out
    return row,text
def bank(m):return render(public(),choices(m),observations(m))
def source(m):
    return list(dict.fromkeys([p for p in codes(m)+paths()if p.suffix!='.json']+[
        ROOT/'src'/'draftreader.py',ROOT/'src'/'skill_prior.py',ROOT/'env'/f'olmo{m}.json',ROOT/'notes'/'350_reader_pre.md']))
def fingerprints(m):
    return {p:sha(HOME/p)for p in ('manifest.json',f'choices{m}.json',f'obs{m}.json')}
def label(m,j,n):return f'reader350_{m}_{j}of{n}'
def parts(m):return {'1':1,'7':3}[m]
def generate(m,j):
    n=parts(m);j=int(j);assert 0<=j<n
    import torch
    from skill_prior import get_reader
    from lmcore import make_run,meta,now
    start=now()
    dst=make_run(label(m,j,n),SimpleNamespace(m=m,j=j,n=n),source(m))
    row,dictx=bank(m)
    keys=sorted(dictx)[j::n];x=[dictx[k]for k in keys]
    print('requests',m,j,len(keys),max(map(len,x)),flush=True)
    reader=get_reader('olmo'+m,350,dst)
    reader.check_suffix(x[::59])
    out=np.empty((len(keys),reader.net.config.hidden_size),np.float32)
    vals=np.empty(len(keys),np.float32)
    order=np.argsort(list(map(len,x)),kind='stable')
    length=np.zeros(len(keys),np.int64)
    with torch.inference_mode():
        gap=reader.verify(reader.encode(x[:2]))
        reader.net.eval()
        for a in range(0,len(keys),2048):
            chunk=order[a:a+2048];step=64 if len(x[chunk[-1]])<=1400 else 24
            for b in range(0,len(chunk),step):
                idx=chunk[b:b+step]
                encoded=reader.encode([x[i]for i in idx])
                h=reader.hidden(encoded);logit=torch.nn.functional.linear(h,reader.weights)
                length[idx]=encoded[1].cpu().numpy()+1
                out[idx]=h.cpu().numpy()
                vals[idx]=(logit[:,1]-logit[:,0]).cpu().numpy()
            print('batch',m,j,a+len(chunk),round(now()-start,1),flush=True)
        w=reader.weights.cpu().numpy()
    assert np.isfinite(out).all()and np.isfinite(vals).all()and np.all(length>0)
    err=float(np.abs(out@(w[1]-w[0])-vals).max())
    assert err<.001
    y=out.astype(np.float16)
    assert np.array_equal(y,out)
    cache=dst/'features.npz'
    np.savez(cache,H=y,w=w,logit=vals,length=length)
    meta(dst/'done.json',dict(keys=keys,input=fingerprints(m),wall=now()-start,sha=sha(cache),
            total=int(length.sum()),peak=torch.cuda.max_memory_allocated()/2**20,gap=gap,err=err,counts=reader.counts))
    print('verified',m,j,len(y),length.sum(),err,round(now()-start,1),flush=True)
def load(m):
    row,text=bank(m)
    n=parts(m);allkeys=sorted(text);ids={k:i for i,k in enumerate(allkeys)}
    L=np.empty(len(allkeys),np.float32);B=np.zeros(len(allkeys),np.int64);H=None
    origin=[];src={p.name:sha(p)for p in source(m)};f=fingerprints(m)
    for j in range(n):
        [end]=(ROOT/'runs').glob(label(m,j,n)+'_*/done.json')
        d=end.parent;meta=read(end);origin.append(d.name)
        assert read(d/'args.json')==dict(m=m,j=j,n=n)and meta['input']==f
        assert src==read(d/'hashes.json')and all(sha(d/'code'/k)==v for k,v in src.items())
        assert meta['keys']==allkeys[j::n]and sha(d/'features.npz')==meta['sha']
        data=np.load(d/'features.npz')
        if H is None:
            w=data['w'];H=np.empty((len(allkeys),w.shape[1]),np.float32)
        assert np.array_equal(w,data['w'])
        H[j::n]=data['H']
        L[j::n]=data['logit'];B[j::n]=data['length']
        assert B[j::n].sum()==meta['total']
    assert np.max(abs(H@(w[1]-w[0])-L))<.001
    assert np.all(B>0)
    return {u:[ids.get(k,-1)for k in keys]for u,keys in row.items()},H,L,B,w,origin
if __name__=='__main__':generate(*sys.argv[1:])
