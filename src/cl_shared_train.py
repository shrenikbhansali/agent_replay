"""Adapt a local reader to a second client cohort. Free complete names and candidate name likelihoods."""
from cl_shared import *
from cl_open import init_lm,Packed,check_lm,train_step,causal,decode,now,torch,meta
from lmcore import make_run
from reload import restore
import argparse

def pack(r,rows):
    return Packed(r,[v[0]for v in rows],[v[1]for v in rows],TOTAL)
@torch.no_grad()
def probe(r,rows):
    r.net.eval()
    # Both candidates in price order, independent of display and history. Compare through EOS.
    prompts=[row['request']for row in rows for opt in row['options']]
    names=[opt[0]for row in rows for opt in row['options']]
    p=Packed(r,prompts,names,32)
    results=[];lengths=[];first=[];skips=[]
    for batch in p.data:
        _,_,_,token,lens,_,_=batch
        z,logits=causal(r,batch,'eval')
        n=lens.long().cpu().tolist()
        labels=token.cpu().tolist()
        indices=[];pos=0
        for a,b in zip(n[::2],n[1::2]):
            one,two=labels[pos:pos+a],labels[pos+a:pos+a+b]
            j=next(i for i,(x,y)in enumerate(zip(one,two))if x!=y)
            indices.extend([pos+j,pos+a+j]);skips.append(j)
            pos+=a+b
        assert pos==len(token)
        indices=torch.tensor(indices,device=logits.device)
        target=token[indices]
        first.append(torch.log_softmax(logits[indices],dim=1).gather(1,target[:,None]).squeeze(1))
        results.append(-z*lens);lengths.append(lens)
        del logits
    def vector(v):
        ans=torch.cat(v).cpu().numpy().reshape(-1,2)
        assert ans.shape==(len(rows),2)and np.isfinite(ans).all()
        return ans
    scores=dict(full=vector(results),length=vector(lengths),first=vector(first),skips=np.array(skips))
    assert np.all(scores['length']>1)and np.max(scores['full'])<.01
    return scores,p.describe()

def run(a):
    start=now()
    m,s,h,k=a.model,a.seed,a.history,a.arm
    paths=[__file__,ROOT/'src/cl_shared.py',ROOT/'src/cl_shared_check.py',ROOT/'src/cl_shared_tokens.py',
           ROOT/'src/cl_travel_train.py',ROOT/'notes/179_shared_pre.md',ROOT/'notes/179_shared_audit.md',PROOF,ROOT/'env/cl_travel.json',
           *[ROOT/'src'/f'{v}.py'for v in ('cl_travel','cl_travel_check','cl_travel_screen','cl_delta','routes',
                                         'cl_open','reload','cl_travel_tokens')],
           *[ROOT/'notes'/f'{v}.md'for v in ('172_travel_screen','173_preferences_pre','173_protocol','173_audit')]]
    dst=make_run(runlabel(m,s,h,k,a.schedule),a,paths)
    ref=proof(s,h,k,a.schedule)
    rows=training(s,h,k,a.schedule)
    assert ref['train']==fp(rows) and sha(FEED)==ref['corpus']and len(rows)==int(ref['rows'])
    r=init_lm(m,s,dst)
    d=dict(model=m,seed=s,h=h,arm=k,schedule=a.schedule,proof=sha(PROOF),corpus=sha(FEED))
    if k!='warm':
        prv=locate(m,s,h,'warm',a.schedule);metadata=load(prv/'complete.json')
        assert (m,s,h,'warm')==tuple(metadata[t]for t in ('model','seed','h','arm'))
        assert load(prv/'hashes.json')==load(dst/'hashes.json')
        assert metadata['adapter']==sha(prv/'adapter/adapter_model.safetensors')
        restore(r,prv,as_initial=True)
        d.update(parent=prv.name,parent_sha=sha(prv/'complete.json'))
    r.reset()
    ck=pack(r,episodes(s,h,'learn',a.schedule)[:TOTAL]).data[0]
    d['check']=check_lm(r,ck)
    if k!='warm':
        d['reload']=float(np.max(abs(np.array(d['check']['initial'])-metadata['saved'])))
        print('reload',d['reload'],flush=True)
        assert d['reload']<.2
    p=Packed(r,[row[0]for row in rows],[row[1]for row in rows],len(rows)//N)
    assert len(p.data)==N
    d['train']=dict(fp=fp(rows),**p.describe())
    print('begin',k,d['train'],now()-start,flush=True)
    t=now();trace=[]
    for step,b in enumerate(p.data,1):
        trace.append(train_step(r,lambda:causal(r,b)[0].mean()))
        if step%128==0:print(step,torch.stack(trace[-128:]).mean(0).tolist(),now()-t,flush=True)
    d['train_s']=now()-t
    assert r.counts['steps']==N and r.counts['train']==p.real and r.counts['train_padded']==p.padded
    arr=torch.stack(trace).cpu().numpy()
    assert arr.shape==(N,2)and np.isfinite(arr).all()
    np.save(dst/'curve.npy',arr)
    del p
    r.net.eval()
    with torch.no_grad():d['saved']=causal(r,ck,'eval')[0].cpu().tolist()
    r.save(dst/'adapter')
    d.update(curve=sha(dst/'curve.npy'),adapter=sha(dst/'adapter/adapter_model.safetensors'))
    meta(dst/'trained.json',d)
    print('trained',dst.name,now()-start,flush=True)
    rows=tests(s)
    assert fp(rows)==ref['eval']
    t=now()
    text=[x['request']for x in rows]
    pred,cost=decode(r,text,batch=64,limit=40)
    eos=r.tok.eos_token_id
    assert cost['truncated']==sum(eos not in a for a in pred['ids'])
    meta(dst/'answers.json',pred)
    d.update(prompts=fp(text),eval=fp(rows),generated=cost,eos=eos,answers=sha(dst/'answers.json'),decode_s=now()-t)
    print('decoded',cost,d['decode_s'],flush=True)
    t=now()
    scores,details=probe(r,rows)
    np.savez(dst/'scores.npz',**scores)
    d.update(scores=sha(dst/'scores.npz'),scoring=details,probe_s=now()-t,
             seconds=now()-start,counts=r.counts,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    meta(dst/'complete.json',d)
    print('complete',dst.name,d['seconds'],r.counts,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('history',type=int,choices=(0,1));p.add_argument('arm',choices=TAGS)
    p.add_argument('schedule',choices=SCHEDULES)
    run(p.parse_args())
