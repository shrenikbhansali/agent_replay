"""One decision per candidate. Share only the common query prefix across a set of Yes/No scores."""
import sqlite3,sys,os,functools,collections,json,time,math
from pathlib import Path
import release701 as release
from release701 import ROOT,hx,sha,put,load
from seal511 import FixedSize
LABELS=('No','Yes')
MAX=2688
OUT=ROOT/'results/program/702'
def chat(t,text):return t.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True)
def message(q,view,history=()):
    header=('Does the task need the candidate tool? Consider all steps including looking things up and making changes. '
            'Respond with Yes or No. Each candidate is judged independently.')
    if view:header+='\nAvailable tools:\n'+'\n'.join(view)
    for x,t in history:
        header+='\nPast request: '+x+'\nTools used: '+', '.join(t)
    return header+'\nTask: '+q+'\nCandidate tool:\n'
def tokenize(m):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    if t.pad_token_id is None:t.pad_token=t.eos_token
    t.padding_side='right'
    return FixedSize(t)
def prepare(t,q,view,candidates,history=(),check=False):
    assert len(candidates)==len(set(candidates))and len(candidates)>1
    msg=message(q,view,history)
    mark='SPLIT_MARK_702_gqqh'
    left,right=chat(t,msg+mark).split(mark)
    assert left.endswith('\n')and right
    prefix=t.encode(left,add_special_tokens=False)
    tails=t([v+right for v in candidates],add_special_tokens=False).input_ids
    assert 0<len(prefix)<MAX and all(0<len(s)<128 for s in tails)
    if check:
        raw=[chat(t,msg+v)for v in candidates]
        assert raw==[left+v+right for v in candidates]
        ids=t(raw,add_special_tokens=False).input_ids
        assert ids==[prefix+s for s in tails]
        labels=t(list(LABELS),add_special_tokens=False).input_ids
        assert [len(r) for r in labels]==[1,1]
        for i,s in enumerate(LABELS):
            assert ids[i]+labels[i]==t.encode(raw[i]+s,add_special_tokens=False)
    return prefix,tails
def chunks(item,cap=MAX):
    prefix,tails=item
    start=0;n=len(prefix)
    for j,t in enumerate(tails):
        assert len(prefix)+len(t)<=cap
        if n+len(t)>cap:
            assert j>start
            yield start,j,(prefix,tails[start:j])
            start=j;n=len(prefix)
        n+=len(t)
    assert start<len(tails)
    yield start,len(tails),(prefix,tails[start:])
def costs(item):
    p,q=item
    lengths=[len(s)for s in q];parts=list(chunks(item))
    used=[len(prefix)+sum(len(z)for z in tails)for _,_,(prefix,tails)in parts]
    return dict(decisions=len(q),tokens=len(p)*len(q)+sum(lengths),packed=sum(used),squares=sum(n*n for n in used),calls=len(parts),
               prefix=len(p),maximum=max(used),maxlogical=len(p)+max(lengths))
def pack(prefix,tails):
    import torch
    n=len(prefix);ids=list(prefix);positions=list(range(n));groups=[0]*n;last=[]
    for k,tokens in enumerate(tails,1):
        ids.extend(tokens);groups.extend([k]*len(tokens));positions.extend(range(n,n+len(tokens)))
        last.append(len(ids)-1)
    assert len(ids)==len(positions)==len(groups)<=MAX
    row,pos,branch,sel=[torch.as_tensor(z,device='cuda',dtype=torch.long)for z in (ids,positions,groups,last)]
    legal=((branch[None,:]==0)|(branch[None,:]==branch[:,None]))&(pos[None,:]<=pos[:,None])
    bias=torch.zeros(legal.shape,dtype=torch.bfloat16,device='cuda')
    bias.masked_fill_(~legal,torch.finfo(bias.dtype).min)
    return row.view(1,-1),pos.view(1,-1),bias[None,None,:,:],sel
def score(r,part):
    import torch
    ids,pos,mask,sel=pack(*part)
    out=r.decoder(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,return_dict=True).last_hidden_state
    logits=torch.nn.functional.linear(out[0,sel].float(),r.weights)
    return logits[:,1]-logits[:,0]
def ordinary(r,item):
    import torch
    p,ts=item;w=len(p)+max(map(len,ts))
    pieces=[]
    for j in range(0,len(ts),max(1,4096//w)):
        tails=ts[j:j+max(1,4096//w)]
        pad=r.tok.pad_token_id
        ids=torch.tensor([p+s+[pad]*(w-len(p)-len(s))for s in tails],device='cuda')
        ix=torch.as_tensor([len(p)+len(s)-1 for s in tails],device='cuda')
        x=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
        z=torch.nn.functional.linear(x[torch.arange(len(tails),device='cuda'),ix].float(),r.weights)
        pieces.append(z[:,1]-z[:,0])
    return torch.cat(pieces)
def packed(r,item):
    import torch
    return torch.cat([score(r,z)for _,_,z in chunks(item)])
def loss(logits,labels):
    import torch
    assert len(labels)==len(logits)and min(labels)==0 and max(labels)==1
    z=torch.tensor(labels,dtype=torch.float32,device='cuda')
    n=sum(labels)
    cost=.5*(z/n+(1-z)/(len(z)-n))
    return (cost*torch.nn.functional.binary_cross_entropy_with_logits(logits,z,reduction='none')).sum()
def selftest(r):
    import torch
    names=['look_up_room','get_speaker','set_volume','reserve_seat','list_tables','move_booking','count_guests','send_email']
    q='Look up the room, count the guests and send me an email.'
    item=prepare(r.tok,q,names,names,check=True)
    labels=[1,0,0,0,0,0,1,1]
    r.net.eval()
    with torch.no_grad():
        base=ordinary(r,item)
        tree=packed(r,item)
        altered=[x.copy()for x in item[1]];altered[0][0]=altered[1][0]
        assert altered[0][0]!=item[1][0][0]
        other=packed(r,(item[0],altered))
        gap=(base-tree).abs().max().item()
        leak=(tree[1:]-other[1:]).abs().max().item()
        lm=chat(r.tok,message(q,names)+names[0])
        assert r.encode([lm])[1].item()==len(item[0])+len(item[1][0])-1
        official=r.verify(r.encode([lm]))
    def grad(single):
        r.net.zero_grad(set_to_none=True)
        logits=ordinary(r,item)if single else packed(r,item)
        cost=loss(logits,labels)
        cost.backward()
        v=torch.cat([p.grad.flatten()for p in r.params]).detach().clone()
        assert torch.isfinite(v).all() and torch.norm(v)>0
        return v,cost.item()
    x,u=grad(True);y,v=grad(False)
    cosine=float(torch.nn.functional.cosine_similarity(x,y,dim=0))
    diff=float(torch.norm(y-x)/torch.norm(x))
    r.net.zero_grad(set_to_none=True)
    report=dict(gap=gap,leak=leak,ordinary=u,packed=v,cosine=cosine,relative=diff,official=official)
    print('compared',report,flush=True)
    assert leak<1e-5 and gap<.4 and abs(u-v)<.09 and cosine>.97 and diff<.25
    return report
def actor(m,d,seed=10701):
    from lmcore import Reader
    import torch
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    r=Reader(m,seed,d,labels=LABELS,target='full',rank=8,lr=.0001)
    r.reset();r.net.eval()
    return r
def main(m):
    import torch
    job=os.environ['SLURM_JOB_ID'];d=OUT/m/job;d.mkdir(parents=True,exist_ok=False)
    r=actor(m,d)
    report=selftest(r)
    rows=[]
    for domain in ('calendar','hybrid'):
        stage=len(release.PLAN[domain][0])
        options=release.get(domain,0,stage,'menu')
        x=release.get(domain,0,stage,'public')
        if not x:x=release.get(domain,1,stage,'public')
        item=prepare(r.tok,x[0]['q'],options,options,check=True)
        with torch.no_grad():
            expected=ordinary(r,item);actual=packed(r,item)
            diff=(expected-actual).abs()
            y=dict(domain=domain,fee=costs(item),max=float(diff.max()),avg=float(diff.mean()))
            print('long test',y,flush=True)
            assert y['max']<.6 and y['avg']<.12
            rows.append(y)
        r.net.zero_grad(set_to_none=True)
        tick=time.monotonic()
        for start,end,z in chunks(item):
            score(r,z).sum().backward()
        torch.cuda.synchronize()
        print('cost',domain,round(time.monotonic()-tick,3),torch.cuda.max_memory_allocated()/2**30,flush=True)
    assert all(torch.equal(p,q)for p,q in zip(r.params,r.initial))
    print('verified',put(d/'verified.json',dict(job=job,reference=report,expanded=rows,code=sha(Path(__file__)),
            source=sha(release.LOCK),env=sha(d/'environment.json'))))
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
