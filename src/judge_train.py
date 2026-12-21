"""Learn from the actual failed and accepted trials, then replay the next collection program."""
import argparse,json
import numpy as np, torch
from torch.nn import functional as F
from solver_data import ROOT,sha
from lmcore import make_run,now,meta,Reader
from judge_game import data,World,Compiler,stats,compact,example,N,ROLES,TOOL,opposite

def prompt(q,r):
    assert r['pred']is not None
    return ('Check whether the proposed solution gives the correct answer to the question.'
            '\n\nQuestion\n'+q+'\n\nSolution\n'+r['text'].strip()+
            '\n\nNumerical result\n'+r['pred']+'\n\nIs this answer correct? Reply yes or no.\nAnswer:')
def display(qs,grid):
    return {(k,ROLES.index(t['role'])):prompt(qs[k],t)for k,row in grid.items() for t in row if t['pred']is not None}
def from_episodes(log):
    answers={};pairs=[]
    for ep in log:
        triple=example(ep)
        if triple is None:continue
        k,i,j=triple
        pairs.append(triple)
        for r in ep['trace']:
            z=ROLES.index(r['role'])
            if z in (i,j):answers[k,z]=prompt(ep['q'],r)
    return pairs,answers
def prepare_eval(qs,answers):
    index={k:l for l,k in enumerate(qs)}
    cells=sorted(answers,key=lambda ki:len(answers[ki]))
    return (len(qs),[index[k]for k,r in cells],[r for k,r in cells],[answers[z]for z in cells])

@torch.inference_mode()
def score(reader,spec,batch):
    size,k,i,text=spec
    reader.net.eval()
    out=[]
    for h in range(0,len(text),batch):
        z=reader.logits(reader.encode(text[h:h+batch]))
        out.append(z[:,1]-z[:,0])
    allscores=torch.cat(out).cpu().numpy()
    assert np.isfinite(allscores).all()
    arr=np.full((size,N),np.nan)
    arr[k,i]=allscores
    return arr

def pref(z,_):
    val=(z[:,1]-z[:,0]).view(-1,2)
    return F.softplus(val[:,1]-val[:,0]).mean()
def check_loss():
    z=torch.tensor([[1.,2.],[1.,1.],[0.,-1.],[.5,-.5]])
    assert abs(pref(z,None).item()-np.mean(np.log1p(np.exp([-1.,0.]))))<1.e-6
def indices(n,k,rng):
    assert n
    return np.concatenate([rng.permutation(n)for _ in range((k+n-1)//n)])[:k]
def fit(reader,answers,pairs,a,rng):
    assert len(pairs)
    track=[];order=[]
    ids=indices(len(pairs),a.bs*a.steps,rng)
    for sub in ids.reshape(a.steps,a.bs):
        chosen=[pairs[j]for j in sub]
        order.extend(chosen)
        xy=[answers[k,r]for k,i,j in chosen for r in (i,j)]
        track.append(reader.step(reader.encode(xy),None,pref))
    curve=torch.stack(track).cpu().numpy()
    assert np.isfinite(curve).all()
    return order,curve

def files():
    return [__file__,ROOT/'notes/257_pairs_pre.md']+[ROOT/'src'/f'{name}.py' for name in
           ('judge_game','solver_data','solver_prompts','lesson_flow','lesson_twin','solver_prepare')]
def run(a):
    check_loss()
    start=now()
    d=make_run(f'judge257_{a.source}_{a.mode}_{a.tag}',a,files())
    pq,pilot,h1=data(a.source,'pilot')
    vq,valid,h2=data(a.source,a.split)
    p=Compiler(pilot)
    wt=a.mode in ('weights','adaptive')
    aq=display(pq,pilot)
    ps=prepare_eval(pq,{(k,r):aq[k,r]for k,i,j in p.pos for r in (i,j)})
    vs=prepare_eval(vq,display(vq,valid))
    assert set(pq).isdisjoint(vq)
    inputs=dict(pilot=h1,valid=h2)
    if a.mode!='pilot':
        w=World(a.source,a.stream)
        assert not(set(pq)|set(vq))&set(w.keys)
        inputs['stream']=w.digest
        split=np.array_split(w.keys,a.rounds)
    print('inputs',a.mode,inputs,flush=True)
    r=Reader(a.student,a.seed,d,labels=(' no',' yes'),target='full',rank=a.rank,lr=a.lr)
    r.reset()
    r.check_suffix(vs[-1][::55])
    r.verify(r.encode(vs[-1][:4]))
    rounds=[];history=[];programs=[];prices=[];judgments=[];fits=[]
    rng=np.random.default_rng(a.seed)
    dev=[score(r,vs,a.batch)]
    print('ready',round(now()-start,2),flush=True)
    for step in range(a.rounds):
        t0=now()
        record=dict(round=step+1)
        if a.mode!='pilot':
            model=score(r,ps,a.batch) if wt else None
            if wt:judgments.append(model)
            f,c=p.compile(a.mode,history,model)
            programs.append(f);prices.append(c)
            episodes=list(w.episodes(list(split[step]),f,a.sampling))
            pairs,answers=from_episodes(episodes)
            history.extend(pairs)
            record.update(totals=stats(episodes),log=compact(episodes),pairs=pairs)
            if not pairs:
                # Possible for very concentrated strongest-first baselines. Replay a previous pair if present.
                if not history:
                    record.update(skipped=True)
                    rounds.append(record)
                    dev.append(dev[-1])
                    print('empty round',step+1,flush=True)
                    continue
                pairs,answers=old
            else:old=(pairs,answers)
        else:
            pairs,answers=p.pos,aq
            record.update(totals=dict(subjects=len(pq),calls=len(pq)*N,pairs=len(pairs)),pairs=pairs)
        t1=now()
        order,loss=fit(r,answers,pairs,a,rng)
        t2=now()
        fits.append(loss)
        dev.append(score(r,vs,a.batch))
        t3=now()
        record.update(order=order,prices=t1-t0,fit=t2-t1,score=t3-t2,counts=r.counts.copy())
        rounds.append(record)
        print('round',step+1,len(pairs),'tool wins',sum(i in TOOL for _,i,j in pairs),'mean loss',np.round(loss.mean(0),4),
           'times',*(round(y,1) for y in (t1-t0,t2-t1,t3-t2)),flush=True)
    np.savez_compressed(d/'states.npz',dev=np.asarray(dev),pilot=np.asarray(judgments),programs=np.asarray(programs),
              prices=np.asarray(prices),curves=np.asarray(fits))
    meta(d/'blocks.json',rounds)
    r.net.save_pretrained(str(d/'adapter'),safe_serialization=True)
    hashes={str(f.relative_to(d)):sha(f)for f in (d/'states.npz',d/'blocks.json',d/'adapter/adapter_model.safetensors')}
    meta(d/'complete.json',dict(inputs=inputs,hashes=hashes,counts=r.counts,wall=now()-start,
         vram=torch.cuda.max_memory_allocated()/2**20))
    print('done',a.source,a.mode,r.counts,round(now()-start,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('mode',choices=['random','gain','avoid','adaptive','memory','weights','best','tool','text','pilot'])
    p.add_argument('tag')
    p.add_argument('--student',default='olmo1')
    p.add_argument('--split',default='v0')
    p.add_argument('--stream',default='learn')
    p.add_argument('--seed',type=int,default=257)
    p.add_argument('--sampling',type=int,default=257)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--bs',type=int,default=8)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--batch',type=int,default=40)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--lr',type=float,default=3e-5)
    run(p.parse_args())
