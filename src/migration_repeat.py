"""Compare replay of already requested 1B numeric completions. No labels."""
from migration import *
from migration_worker import Engine
from lmcore import make_run,meta,seed_all,now
from contextlib import nullcontext
import argparse
import torch
import stats_io as io


def implementation(net,option):
    if option=='eager':
        net.set_attn_implementation('eager')
        assert net.config._attn_implementation=='eager'
    if option=='math':
        return torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH])
    return nullcontext()


def align(x,index):
    back={int(v):j for j,v in enumerate(x['idx'])}
    j=[back[int(i)] for i in index]
    return {k:v[j] for k,v in x.items()}


def compare(a,b,task,option,condition):
    assert np.array_equal(a['idx'],b['idx'])
    diff=a['completion']!=b['completion']
    pos=np.where(diff.any(axis=1),np.argmax(diff,axis=1),-1)
    rec=dict(task=task,attention=option,setting=condition,compared=len(diff),
        tokens=int(sum(a['tok']!=b['tok'])),number=int(sum(a['pred']!=b['pred'])),
        marker=int(sum(a['marked']!=b['marked'])),cap=int(sum(a['limit']!=b['limit'])),
        first_different=int(pos[pos>=0].min()) if (pos>=0).any() else -1)
    assert rec['tokens']==diff.any(axis=1).sum()
    print(rec)
    return rec


@torch.inference_mode()
def main(args):
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    launch=load(plan('screen'))
    for file,h in launch['code'].items():assert h==digest(ROOT/'src'/file)
    run=make_run('compare_mig_'+args.option,args,[ROOT/'src'/f for f in ['migration_repeat.py','migration_worker.py','migration.py']]+[ROOT/'notes/75_ordercheck.md'])
    engine=Engine(0,launch)
    reports=[];time=[];prog=now()
    with implementation(engine.net,args.option):
        for t in [2,3]:
            engine.attach(t)
            root,=[f.parent for f in io.RUNS.glob(runfile('screen',t,0,0)+'_*/done.json')]
            record=load(root/'done.json')
            check_digest(root,record)
            data=restore(root/f'out_{t}.npz')
            ix=data['idx'][:96]
            assert len(ix)==96
            original=align(data,ix)
            normal=engine.predict(ix)
            reports.append(compare(original,normal,t,args.option,'paid_vs_original_order'))
            reorders={'same':ix,'same_batches':np.roll(ix.reshape(3,32)[:,::-1],3,axis=1).ravel(),
                     'new_batches':ix.reshape(3,32).T.ravel(),'subset':ix[:8][::-1]}
            np.savez(run/f'normal_{t}.npz',**normal)
            for cond,order in reorders.items():
                test=engine.predict(order)
                z=align(normal,order)
                reports.append(compare(z,test,t,args.option,cond))
                np.savez(run/f'{cond}_{t}.npz',**test)
            time.append(dict(task=t,**engine.totals))
    print('elapsed',now()-prog)
    meta(run/'evidence.json',dict(comparisons=reports,usage=time))
    io.write(f'migration/repeat_{args.option}.csv',reports)
    meta(run/'done.json',dict(evidence=digest(run/'evidence.json'),elapsed=now()-prog,device=torch.cuda.get_device_name()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('option',choices=['sdpa','eager','math'])
    main(p.parse_args())
