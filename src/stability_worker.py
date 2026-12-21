"""Full consistency assays on the two generation tests. No labels."""
from stability import *
from migration_repeat import implementation
from migration_worker import Engine
from lmcore import make_run,meta,seed_all,now
import argparse,platform
import torch,transformers


@torch.inference_mode()
def main(a):
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    sig=validate(a.signature)
    assert (a.v,a.side,a.part) in parts()
    option,device=config(a.v)
    actual=torch.cuda.get_device_name()
    assert device in actual.lower()
    assert torch.cuda.is_bf16_supported()
    launch=load(plan('screen'))
    for file,h in launch['code'].items():assert h==sig['code'][file]
    t0=now()
    key=runkey(a.v,a.side,a.part)
    run=make_run(key,a,[ROOT/'src'/f for f in FILES]+[DECISION])
    engine=Engine(a.side,launch)
    assert launch['models'][engine.name]==digest(ROOT/'env'/(engine.name+'.json'))
    meta(run/'environment.json',dict(model=engine.man,torch=torch.__version__,device=actual,
            cuda=torch.version.cuda,transformers=transformers.__version__,python=platform.python_version(),numpy=np.__version__))
    files=[run/f for f in ['environment.json','args.json','hashes.json']]
    torch.cuda.reset_peak_memory_stats()
    compute=[]
    with implementation(engine.net,option):
        assert engine.net.config._attn_implementation==option
        for t in [2,3]:
            engine.attach(t)
            ix=ids(a.v,a.side,t,a.part)
            assert sha(ix)==sig['order'][key+'_'+str(t)]
            x=engine.predict(ix)
            out=run/f'out_{t}.npz'
            with open(out,'xb') as f:np.savez(f,**x)
            files.append(out)
            rec=dict(variant=a.v,side=a.side,part=a.part,task=t,dataset=TASKS[t],worker=run.name,
                   backend=option,model=engine.name,device=actual,**engine.totals)
            print(rec)
            compute.append(rec)
    footer=dict(signature=a.signature,compute=compute,load_s=engine.load,peak_mib=torch.cuda.max_memory_allocated()/2**20,
        wall_s=now()-t0,files={f.name:digest(f) for f in files})
    print(stamp(run/'done.json',footer))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('v',choices=VARIANTS)
    p.add_argument('side',type=int)
    p.add_argument('part',type=int)
    p.add_argument('signature')
    main(p.parse_args())
