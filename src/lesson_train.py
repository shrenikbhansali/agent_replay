"""Train successor agents from actual tool interactions. Only source simulators are available here."""
import argparse,sys
from lesson_stream import *
from skill_search import summary,VOC,vocab,prior
from skill_learn import staff,get_reader,inputs,verify_zero,grid,make_run,now,meta
import torch
sys.path.append(str(ROOT/'.flowdeps'))

def train_batch(r,txt,ids,label):
    ls=[]
    for j in range(0,len(label),32):
        batch=[txt[k]for k in ids[j:j+32]]
        yp=torch.tensor(label[j:j+32],device='cuda',dtype=torch.long)
        ls.append(r.step(r.encode(batch),yp))
    v=torch.stack(ls)
    assert torch.isfinite(v).all()
    return v.detach().cpu().numpy()

def learn(a,modes):
    start=now()
    s=a.seed
    model=a.model
    src=streamfile(s)
    dst=make_run(f'lesson235_{model}_{s}_{modes[0]}',a,staff()+[VOC,__file__,ROOT/'src/lesson_flow.py',
                ROOT/'src/lesson_stream.py',ROOT/'src/skill_folds.py',ROOT/'notes/235_loop_pre.md'])
    stream=source235(s)
    before=sha(src)
    txt=inputs(vocab)
    r=get_reader(model,s,dst)
    init,gap=verify_zero(r,txt,model)
    np.save(dst/'init.npy',init)
    full={}
    for mode in modes:
        t=now()
        r.reset()
        state=init.mean(0).astype(float)
        log=[];history=[]
        d=dst/mode
        d.mkdir()
        for j in range(ROUNDS):
            k=d/f'round{j+1}'
            k.mkdir()
            counts=memory(log)
            p=blend(state,counts,j)
            np.save(k/'belief.npy',p)
            log2,recs=collect(stream[j*WIDTH:(j+1)*WIDTH],p,counts,s,mode,j)
            log.extend(log2)
            assert all(restore(obj['log'])==e for obj,e in zip(recs,log2))
            (k/'episodes.json').write_text(json.dumps(recs,separators=(',',':')))
            ids,y,offset=training(log,s,j)
            np.savez(k/'batch.npz',ids=ids,y=y)
            starttrain=now()
            losses=train_batch(r,txt,ids,y)
            np.save(k/'loss.npy',losses)
            assert r.counts['steps']==40*(j+1)
            out=grid(r,txt)
            np.save(k/'grid.npy',out)
            state=out.mean(0).astype(float)+offset
            size=r.save(k/'adapter')
            info=dict(phase=j+1,model=model,mode=mode,offset=offset,steps=r.counts.copy(),elapsed=now()-t,
                      train_seconds=now()-starttrain,summary=summary(log2),queries=sum(len(e.trace)for e in log2),
                      observed=sum(len(x.visible)for e in log2 for x in e.trace),
                      bytes=size,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      files={str(path.relative_to(k)):sha(path)for path in k.rglob('*')if path.is_file() and path.name!='README.md'})
            history.append(info)
            meta(k/'record.json',info)
            print('round',s,model,mode,j+1,info['queries'],info['observed'],round(info['elapsed'],2),flush=True)
        full[mode]=history
        meta(dst/'progress.json',full)
    assert before==sha(src)
    meta(dst/'complete.json',dict(model=model,seed=s,source=before,initial=sha(dst/'init.npy'),gap=gap,
             history=full,wall=now()-start))
    print('completed',s,model,modes,round(now()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['olmo1','olmo7','olmo13'])
    p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('programs',choices=PROGRAMS,nargs='+')
    arg=p.parse_args()
    learn(arg,arg.programs)
