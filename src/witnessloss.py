"""360. Score each verified string under an unadapted recipient, using the identical contexts to training."""
from witness import WH,ROOT,tools,bank,flatten,read,write,sha
from schoollm import tokenize,pack,verify,scripts
from types import SimpleNamespace as NS
import numpy as np,sys,os,math
def name(m,j,n):return f'options360_{m}_{j}of{n}'
def parts(m):return {'1':1,'7':2}[m]
def files(m):return list(dict.fromkeys(tools()+scripts(m)+[ROOT/'src'/'witnessloss.py']))
def batches(order,data,cap=11264):
    u=0
    while u<len(order):
        j=u+1
        while j<len(order):
            n=order[j];v=data[n]
            if j-u>=40 or (len(v[1])+len(v[2]))*(j+1-u)>cap:break
            j+=1
        yield order[u:j];u=j
def run(m,j):
    import torch
    from lmcore import make_run,meta,now
    from skill_prior import get_reader
    import torch.nn.functional as F
    torch.set_num_threads(3);start=now();n=parts(m);j=int(j)
    dst=make_run(name(m,j,n),NS(m=m,j=j,n=n),files(m))
    raw=flatten(bank());r=get_reader('olmo'+m,3541,dst,1.e-4)
    data=tokenize(r.tok,raw)
    r.net.eval();gap=verify(r,data)
    order=sorted(range(j,len(data),n),key=lambda k:len(data[k][1])+len(data[k][2]))
    result={}
    with torch.inference_mode():
        for ix,keys in enumerate(batches(order,data)):
            batch=[data[k]for k in keys]
            ids,y,i,t=pack(r.tok,batch)
            h=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[i,t]
            scores=r.net.get_base_model().lm_head(h).float()
            loss=F.cross_entropy(scores,y,reduction='none')
            greedy=scores.argmax(-1)==y
            lens=[len(row[2])for row in batch]
            assert len(loss)==sum(lens)
            for k,u,p,agree in zip(keys,batch,loss.cpu().split(lens),greedy.cpu().split(lens)):
                assert torch.isfinite(p).all()
                result[str(k)]=dict(inp=len(u[1]),length=len(u[2]),total=float(p.double().sum()),
                    mean=float(p.double().mean()),peak=float(p.max()),agree=int(agree.sum()),loss=p.tolist())
            if ix%40==0:print('batch',m,j,len(result),round(now()-start,1),flush=True)
    assert len(result)==len(order)
    key=write(dst/'measured.json',result)
    meta(dst/'complete.json',dict(bank=sha(WH/'bank.json'),m=m,j=j,n=n,key=key,wall=now()-start,
              peak=torch.cuda.max_memory_allocated()/2**20,gap=gap,job=os.environ['SLURM_JOB_ID']))
    print('complete',m,j,len(result),round(now()-start,1))
def load(m):
    rows=flatten(bank())
    out=[None]*len(rows);src={q.name:sha(q)for q in files(m)}
    for j in range(parts(m)):
        [p]=(ROOT/'runs').glob(name(m,j,parts(m))+'_*/complete.json')
        d=p.parent;z=read(p)
        assert z['m']==m and z['j']==j and z['n']==parts(m)and z['bank']==sha(WH/'bank.json')and z['gap']<.025
        assert src==read(d/'hashes.json')and all(sha(d/'code'/q)==v for q,v in src.items())
        assert z['key']==sha(d/'measured.json')
        r=read(d/'measured.json')
        assert sorted(map(int,r))==list(range(j,len(rows),parts(m)))
        for k,v in r.items():
            assert len(v['loss'])==v['length']and abs(sum(v['loss'])-v['total'])<1.e-7
            assert abs(v['mean']*v['length']-v['total'])<1.e-7 and 0<=v['agree']<=v['length']
            out[int(k)]=v
    return out
if __name__=='__main__':run(*sys.argv[1:])
