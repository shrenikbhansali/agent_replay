"""Task-wise, exactly token-matched supervised replay with equal padded attention shapes."""
import sqlite3
from match533 import *
from train500 import NS,learn,batchcost
import math
CODES=('CL','DL','CH','DH')
def paths():
    return [Path(__file__),MATCH,PLAN,ROOT/'src/match533.py',*base.paths()]
def opts(m,o,d,v):
    assert m in MODELS and o in ORDERS and d in DRAWS and v in CODES
    return NS(m=m,o=o,draw=d,v=v,k=10307,rank=8,lr=.0001,batch=16)
def name(a):return f'paired533_{a.m}_{a.o}_{a.draw}_{a.v}'
def dest(m,o,d):return BASE/m/('order'+o)/('bank'+d)
def pack_plan(x,t,v):
    # Only token lengths determine the padding schedule for both arms.
    # Right-padded device shapes match even when one member of a pair is shorter.
    lens=x['lengths'][t];r=x['pair'][t]
    width=lambda k:sum(lens[k])-1
    tiny=sorted(r['compact']*8,key=width);wide=sorted(r['diverse'],key=width)
    keep=tiny if v[0]=='C'else wide
    envelope=[max(width(a),width(b))for a,b in zip(tiny,wide)]
    sizes=[];n=0
    for j,w in enumerate(envelope):
        if n and (n+1)*w>3584:
            sizes.append([n,envelope[j-1]]);n=0
        n+=1
    sizes.append([n,envelope[-1]])
    assert sum(n for n,w in sizes)==16
    assert all(n*w<=3584 for n,w in sizes)
    return dict(origin=t,keys=keep,shapes=sizes,n=16,inp=r['input'],out=r['output'],padded=sum(n*w for n,w in sizes))
def design(a,tr):
    doc=checks(load(MATCH));x=dict(lengths=doc['lengths'],pair=doc['pairs'][a.draw])
    rows,initial,_=base.data(base.opts(a.m,'S',a.o),tr)
    assert len(rows)==1500
    past={};plans=[];banks={};seen=[]
    for t,new,none in initial:
        assert not none
        for k,v in x['lengths'][t].items():assert v==list(map(len,rows[k][1:]))
        extra=[]
        for rep in range(1 if a.v[1]=='L'else 4):
            for h in sorted(seen,key=lambda h:hx(['533',a.k,t,rep,h])):
                assert h in banks and set(past[h]['keys'])==set(banks[h])
                extra.append(past[h])
        assert set(u for z in new for u in z).isdisjoint(set(k for v in extra for k in v['keys']))
        plans.append((t,new,extra))
        banks[t]=x['pair'][t]['compact'if a.v[0]=='C'else 'diverse']
        past[t]=pack_plan(x,t,a.v);seen.append(t)
    assert sum(len(z)for _,_,z in plans)==(105 if a.v[1]=='L'else 420)
    return rows,plans,banks
def each(rows,z):
    group=[rows[k]for k in z['keys']]
    assert len(group)==z['n']==16
    for part,key in [(1,'inp'),(2,'out')]:assert sum(len(v[part])for v in group)==z[key]
    j=0
    for n,w in z['shapes']:
        block=group[j:j+n];j+=n
        assert len(block)==n and max(len(x)+len(y)-1 for _,x,y in block)<=w
        yield block,w
    assert j==16
def supervised(r,b,w):
    from schoollm import pack
    import torch
    ids,target,i,j=pack(r.tok,b)
    assert w>=ids.shape[1]
    ids=torch.nn.functional.pad(ids,(0,w-ids.shape[1]),value=r.tok.pad_token_id)
    y=r.decoder(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
    logits=r.net.get_base_model().lm_head(y[i,j])
    return torch.nn.functional.cross_entropy(logits.float(),target,reduction='sum'),ids.numel()
def replay(r,rows,steps,a):
    if not steps:return []
    import torch
    from schoollm import adjust
    r.opt=None
    r.opt=torch.optim.AdamW(r.params,lr=a.lr,weight_decay=.01,fused=True)
    r.net.train();log=[]
    for j,b in enumerate(steps):
        lr=adjust(j,len(steps),a.lr)
        for group in r.opt.param_groups:group['lr']=lr
        r.opt.zero_grad(set_to_none=True)
        total=0;used=0
        for block,w in each(rows,b):
            loss,pads=supervised(r,block,w)
            (loss/b['out']).backward()
            total=total+loss.detach();used+=pads
        grad=float(torch.nn.utils.clip_grad_norm_(r.params,1.,error_if_nonfinite=True))
        r.opt.step()
        assert math.isfinite(grad)and math.isfinite(float(total))and used==b['padded']
        log.append(dict(**b,lr=lr,loss=float(total/b['out']),grad=grad))
    r.opt.zero_grad(set_to_none=True)
    return log
def validate(a,rows,plans,banks,trace):
    from schoollm import adjust
    assert len(plans)==len(trace)==15
    for i,((task,new,extra),s)in enumerate(zip(plans,trace)):
        assert task==s['task']and s['retain']==banks[task]
        for recs,which in [(new,'new'),(extra,'extra')]:
            assert len(s[which])==len(recs)
            for j,(obs,z)in enumerate(zip(s[which],recs)):
                assert all(math.isfinite(obs[k])for k in ('loss','grad'))and obs['lr']==adjust(j,len(recs),a.lr)
                raw={k:v for k,v in obs.items()if k not in ('lr','loss','grad')}
                if which=='new':assert raw==dict(keys=z,**batchcost([rows[k]for k in z]))
                else:
                    assert raw==z and len(z['keys'])==16
                    assert sum(len(b)*w for b,w in each(rows,z))==z['padded']
def run(a):
    import torch
    from lmcore import make_run,now,meta
    from schoollm import save,verify
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    start=now();d=make_run(name(a),a,paths())
    r=base.reader(a,d);rows,plans,banks=design(a,r.tok)
    verify(r,[rows[k]for k in plans[0][1][0]])
    trace=[];tic=now()
    for i,(t,new,past)in enumerate(plans):
        left=learn(r,rows,new,a);right=replay(r,rows,past,a)
        w=save(r,d/f'stage{i+1}.safetensors')
        trace.append(dict(task=t,new=left,extra=right,retain=banks[t],weights=w))
        print('train',a.v,i+1,t,len(left),len(right),round(now()-tic,1),w[:12],flush=True)
    validate(a,rows,plans,banks,trace)
    receipt=put(d/'trained.json',dict(plan=hx(plans),trace=put(d/'trace.json',trace),split=sha(PANEL),
        selection=sha(MATCH),train=now()-tic,peak=torch.cuda.max_memory_allocated()/2**20))
    results=base.decode(a,r,d)
    info=dict(receipt=receipt,read=results,job=os.environ['SLURM_JOB_ID'],wall=now()-start,
              peak=torch.cuda.max_memory_allocated()/2**20)
    meta(d/'complete.json',info)
    print('done',a.v,round(info['wall'],2),flush=True)
def main(m,o,d,v):
    import gc,torch
    conditions=['C'+v,'D'+v]if v in ('L','H')else [v]
    for condition in conditions:
        run(opts(m,o,d,condition));gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])

