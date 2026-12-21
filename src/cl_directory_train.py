"""Learn two new register editions successively, evaluating before assimilating each."""
from cl_directory_score import *
from cl_open import *
from reload import restore
from lmcore import make_run
import argparse

def locate(model,seed,arm='warm'):
    hits=list(ROOT.glob(f'runs/directory_{model}_{seed}_{arm}_*/complete.json'))
    assert len(hits)==1,(model,seed,arm,hits)
    return hits[0].parent
def read(p):return json.loads(p.read_text())
def record(r,stage,folder,queries):
    p=folder/(stage+'.json')
    raw,cost=decode(r,queries,batch=60,limit=48)
    meta(p,raw)
    return dict(fp=fp(queries),sha=sha(p),stats=cost),raw['words']

def evaluate(r,s,stage,out,t0):
    info={}
    info['keys'],keys=record(r,'keys',out,addresses())
    for t,j in which(stage):
        query=test(s,t,j)
        code=tag(t,j)
        data,words=record(r,code,out,[x['text']for x in query])
        score=report(query,words,keys)
        info[code]=dict(**data,score=score,data=fp(query))
        print('after',stage,code,short(score),'truncated',data['stats']['truncated'],now()-t0)
    return info

def package(r,rows,b):
    return Packed(r,[x['text']for x in rows],[x['y']for x in rows],b)
def run(args):
    seed,m,k=args.seed,args.model,args.arm
    start=now()
    paths=['src/cl_delta.py','src/cl_open.py','src/cl_world.py','src/cl_directory_scan.py','src/cl_directory.py',
           'src/cl_directory_score.py','src/reload.py','notes/142_directory_pre.md']
    name=f'directory_{m}_{seed}_{k}'
    out=make_run(name,args,[__file__]+[ROOT/a for a in paths])
    stats=dict(model=m,seed=seed,arm=k,population=fp(population()),source=DIGEST,history={})
    r=init_lm(m,seed,out)
    if k!='warm':
        prev=locate(m,seed);p=read(prev/'complete.json')
        assert sha(prev/'adapter/adapter_model.safetensors')==p['history']['1']['adapter']
        assert stats['population']==p['population']
        assert read(prev/'hashes.json')==read(out/'hashes.json')
        stats.update(parent=prev.name,parent_sha=sha(prev/'complete.json'))
        restore(r,prev,as_initial=True)
    for stage in ([1]if k=='warm'else [2,3]):
        folder=out/str(stage);folder.mkdir()
        r.reset()
        rows,b=stream(seed,stage,k)
        pack=package(r,rows,b)
        phase=dict(train=dict(fp=fp(rows),**pack.describe()))
        print('stage',stage,'train',phase['train'],now()-start)
        phase['check']=check_lm(r,pack.data[0])
        if stage>1:
            hist=p['history']['1']if stage==2 else stats['history']['2']
            x,width=stream(seed,stage-1,'warm'if stage==2 else k)
            init=package(r,x[:width],width)
            with torch.no_grad():
                actual=causal(r,init.data[0],'eval')[0].cpu().numpy()
            gap=float(abs(actual-np.array(hist['saved'])).max())
            print('initial loss discrepancy',gap);phase['reload']=gap
            assert gap<.2
        first=now()
        trace=[]
        for i,batch in enumerate(pack.data,1):
            trace.append(train_step(r,lambda:causal(r,batch)[0].mean()))
            if i==1 or i%128==0:print('step',stage,i,torch.stack(trace[-128:]).mean(0).cpu().tolist(),now()-first)
        assert i==(WARM if stage==1 else STEPS)
        phase['train_s']=now()-first
        curve=torch.stack(trace).cpu().numpy()
        assert np.isfinite(curve).all()
        np.save(folder/'curve.npy',curve)
        r.net.eval()
        with torch.no_grad():phase['saved']=causal(r,pack.data[0],'eval')[0].cpu().tolist()
        path=out/'adapter'if stage in (1,3)else folder/'adapter'
        r.save(path)
        phase.update(adapter=sha(path/'adapter_model.safetensors'),curve=sha(folder/'curve.npy'))
        print('saved',stage,phase['adapter'],now()-start)
        meta(folder/'trained.json',phase)
        phase['eval']=evaluate(r,seed,stage,folder,start)
        phase.update(counts=r.counts.copy(),peak_mib=torch.cuda.max_memory_allocated()/2**20)
        stats['history'][str(stage)]=phase
        meta(out/'partial.json',stats)
        if stage==2:
            # Fresh optimizer without discarding the newly learned edition.
            r.initial=[v.detach().clone()for v in r.params]
    stats.update(total_s=now()-start,device=r.device)
    meta(out/'complete.json',stats)
    print('complete',name,stats['total_s'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('seed',type=int,choices=SEEDS)
    p.add_argument('arm',choices=('warm',*ARMS))
    run(p.parse_args())

