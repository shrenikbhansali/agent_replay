"""One warmed, paired timing trial. No census outcomes are loaded."""
import os,subprocess,argparse
import torch
import time_rules as tr
from release import *
from release_worker import Evaluator
from lmcore import now,make_run


def clock_stats():
    cmd=['nvidia-smi','--id='+os.environ['CUDA_VISIBLE_DEVICES'],
          '--query-gpu=name,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory,utilization.gpu,clocks_event_reasons.active,clocks_event_reasons.hw_slowdown',
          '--format=csv,noheader,nounits']
    p=subprocess.run(cmd,capture_output=True,text=True)
    return dict(status=p.returncode,reading=p.stdout.strip(),errors=p.stderr.strip())


def trial(service,sid,branch,method):
    records=[]
    service.transition.clear()
    buffers={}
    used=np.zeros((4,N),bool)

    def ask(wave,phase,slots,ids):
        out=[]
        for slot in slots:
            service.change(slot)
            score,choice,stats=service.score(ids)
            b='b'+str(len(records))
            grade=choice!=service.key[ids]
            buffers[b+'_ix']=ids
            buffers[b+'_pred']=choice
            buffers[b+'_grade']=grade
            records.append(dict(wave=wave,phase=phase,slot=slot,feature=b,**stats))
            out.append(grade)
        return np.array(out)

    before=clock_stats()
    start=now()
    ans=tr.run(sid,branch,method,ask)
    wall=now()-start
    after=clock_stats()
    assert [v['slot'] for v in service.transition]==[branch,2,3]
    for rec in records:
        slot=rec['slot']
        loc=buffers[rec['feature']+'_ix']
        assert np.all((loc>=0)&(loc<N)) and len(loc)==len(np.unique(loc))==rec['n']
        assert not used[slot,loc].any()
        used[slot,loc]=True
    assert ans['cost']==int(used.sum())<=N
    assert max(v['wave'] for v in records)==ans['rounds']
    save=service.root/(method+'.npz')
    with save.open('xb') as f:np.savez(f,**buffers)
    meta=dict(ans=ans,wall=wall,records=records,before=before,after=after,
              transition=service.transition.copy(),sha=digest(save))
    print(method,ans,wall,after,flush=True)
    return stamp(service.root/(method+'.json'),meta)


def execute(a):
    assert tr.validate_code()==a.signature
    assert torch.cuda.is_bf16_supported()
    torch.backends.cuda.matmul.allow_tf32=False
    t0=now()
    sid=a.sid;branch=a.branch
    path=make_run(tr.name(sid,branch),a,[ROOT/'src'/s for s in tr.SOURCE]+[tr.PLAN])
    service=Evaluator(path,sid,load(SETUP))
    assert tr.family(sid,branch) in service.r.device.lower()
    warm={}
    ids=np.arange(128)
    for slot in [branch,2,3]:
        service.change(slot)
        score,choice,v=service.score(ids)
        warm[f's{slot}']=choice
    warm_path=path/'warm.npz'
    with warm_path.open('xb') as f:np.savez(f,**warm)
    meta=dict(commit=digest(COMMIT),methods=tr.sequence(sid,branch),signature=a.signature,
              warm=digest(warm_path),source=digest(path/'hashes.json'),config=digest(path/'args.json'),
              env=digest(path/'environment.json'),setup=service.r.setup,device=service.r.device,
              warm_counts=service.r.counts.copy(),measured={})
    for method in meta['methods']:
        meta['measured'][method]=trial(service,sid,branch,method)
    meta.update(total=service.r.counts,elapsed=now()-t0)
    print('done',stamp(path/'done.json',meta))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('sid',type=int,choices=range(8))
    parser.add_argument('branch',type=int,choices=range(2))
    parser.add_argument('signature')
    execute(parser.parse_args())
