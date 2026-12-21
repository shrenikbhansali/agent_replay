"""296. Independent deployment passes. Uses no answers."""
from collections import defaultdict
import argparse,torch,numpy as np
from device_policy import (ARMS,rollout,checkpoint,compact,stamp,setup,text,source,sha,read,write,folder,AREACODES,checks)
from lmcore import make_run,meta,now
from skill_prior import get_reader,score
from mms_probe import attach

@torch.inference_mode()
def fixed(r,texts,mb=48):
    if not texts:return np.zeros(0)
    parts=r.tok(texts,add_special_tokens=False,padding=False)['input_ids']
    buckets=defaultdict(list)
    for k,seq in enumerate(parts):
        size=64*((len(seq)+63)//64)
        assert 0<len(seq)<=size<=r.net.config.max_position_embeddings
        buckets[size].append(k)
    out=torch.empty(len(texts),device='cuda',dtype=torch.float32)
    for size,keys in sorted(buckets.items()):
        n=min(mb,max(8,(12288//size)//8*8))
        for j in range(0,len(keys),n):
            ix=keys[j:j+n]
            buf=np.full((n,size),r.tok.pad_token_id,np.int64);idx=np.zeros(n,np.int64)
            for a,k in enumerate(ix):
                row=parts[k];buf[a,:len(row)]=row;idx[a]=len(row)-1
            encoded=(torch.from_numpy(buf).cuda(),torch.from_numpy(idx).cuda(),int(sum(len(parts[k])for k in ix)))
            z=r.logits(encoded)
            out[ix]=z[:len(ix),1]-z[:len(ix),0]
    return out.cpu().numpy().astype(float)
def fast(r,texts,mb):
    if not texts:return np.zeros(0)
    order=np.argsort(list(map(len,texts)),kind='stable')
    result=np.empty(len(texts))
    for k in range(0,len(order),mb):
        ix=order[k:k+mb]
        result[ix]=score(r,[texts[i]for i in ix],mb)
    return result

def evaluate(a):
    tick=now()
    m,alpha,rule=a.size,a.area,a.practice
    area=AREACODES[alpha]
    name=stamp(m,alpha,rule,a.tag)
    dev,data,info,states=setup(m,alpha,rule)
    dest=make_run(name,a,source())
    r=get_reader('olmo'+m,296,dest)
    path=checkpoint(m,alpha,rule)
    attach(r,path)
    r.net.eval()
    sample=[text(area,x,0,0)for x in list(data.values())[:12]]
    readout=r.verify(r.encode(sample[:3]))
    r.check_suffix(sample[:3])
    logs=[];clock=[];tag=folder(m,alpha,rule)/'meta.json'
    # Rotate arms after the first warm-up. Recompute every call in each arm.
    for schedule in a.schedules:
        fn=fixed if schedule=='fixed'else fast
        fn(r,sample,a.batch);now()
        for key in a.variants:
            base={}
            for j in range(a.repeats):
                offset=(2*j)%len(ARMS)
                for arm in ARMS[offset:]+ARMS[:offset]:
                    calls=[]
                    def ask(ix,stage):
                        count=r.counts.copy()
                        t0=now()
                        messages=[text(area,data[u],*e)for u,e in ix]
                        values=fn(r,messages,a.batch)
                        t1=now()
                        calls.append(dict(wall=t1-t0,stage=stage,probes=len(ix),tokens=r.counts['eval']-count['eval'],
                            padded=r.counts['eval_padded']-count['eval_padded']))
                        return values
                    predictions,keys,raw,_,record=rollout(dev,*states[key],info['cal'],arm,ask)
                    output=compact(predictions,dev)
                    if j==0 and arm=='dense':
                        base[0]=output
                        base[1]={k:v for kk,z in zip(keys,raw)for k,v in zip(kk,z)}
                    audit=checks(dev,keys,raw,predictions,base)if base else None
                    suffix=f'{schedule}_{key}_{j}_{arm}'
                    p=dest/(suffix+'.npz')
                    np.savez_compressed(p,names=raw[0],wires=raw[1])
                    seq=[[u,list(e)]for sub in keys for u,e in sub]
                    item=dict(arm=arm,variant=key,schedule=schedule,repeat=j,queries=record['queries'],
                        record=record,scores=sha(p),stages=calls,audit=audit,stem=suffix,
                        decisions=write(dest/f'{suffix}.json',output),index=write(dest/f'{suffix}_index.json',seq))
                    logs.append(item)
                    print('device',suffix,record['queries'],sum(q['tokens']for q in calls),sum(q['padded']for q in calls),
                       round(record['wall'],3),audit,round(now()-tick,1),flush=True)
    assert not r.counts['train']and not r.counts['steps']
    meta(dest/'done.json',dict(name=name,monitor=logs,readout=readout,cal=info['cal'],bank=sha(tag),
            adapter=sha(path),wall=now()-tick,peak=torch.cuda.max_memory_allocated()/2**20,counts=r.counts))
    print('complete',name,len(logs),r.counts,round(now()-tick,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size');p.add_argument('area');p.add_argument('practice');p.add_argument('tag')
    p.add_argument('--batch',type=int,default=64);p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--schedules',default=['fixed','fast'],nargs='+')
    p.add_argument('--variants',default=['small','medium','wide'],nargs='+')
    evaluate(p.parse_args())

