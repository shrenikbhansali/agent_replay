"""Within-device repeat controls. Train only, never touch simulator or evaluation requests."""
import sqlite3,sys,os,time,itertools,math
from pathlib import Path
import torch
import audit789 as audit
from audit789 import cp,design,prev,fit,ROOT,sha,put,load,config,t,panel
from schoollm import loadweights,save,verify
from safetensors.torch import load_file
OUT=ROOT/'results/program/790'
def run(m,s,j,device):
    torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
    assert device in ('H100','H200')and device in torch.cuda.get_device_name(0)
    b=config(m,s,'B');d,z=cp.origin(b,j);tic=time.monotonic()
    paths,history=prev.source(b);reference=paths['VX0'].parent
    original=load(reference/'trace.json');new=load(d/'results.json')
    job=os.environ['SLURM_JOB_ID']
    main=ROOT/'runs'/('_'.join(['numerics790',m,s,device,job]))
    main.mkdir(parents=True,exist_ok=False)
    sig=cp.pins(b)
    for file in (__file__,cp.__file__,audit.__file__):sig['files'][str(Path(file).resolve().relative_to(ROOT))]=sha(Path(file))
    code=panel.snapshot(main,sig)
    r=t.actor(m,main,b.seed,b.lr);tr=r.tok
    rows=[]
    # Each of the two algorithms is run twice on the same device.
    for i,line in enumerate(new,1):
        start=paths['VX'+str(i-1)]
        assert line['start']==sha(start)==original[i-1]['weights']
        base,order,fee=fit.prepare(tr,b,i);table,steps,budget,info=design.prepare(tr,b,i)
        assert budget==line['budget']
        assert [[base[k][1:]for k in xs]for xs in order]==[[table[k][1:]for k in xs]for xs in steps]
        refs={'original':paths['VX'+str(i)],'copy':cp.weight(d,i)}
        checks={'original':original[i]['steps'],'copy':line['trace']}
        result={}
        for name in (['old1','new1','new2','old2']if i%2 else ['new1','old1','old2','new2']):
            r.reset();loadweights(r,start);r.net.eval()
            expected=load_file(str(start),device='cpu')
            for k,v in r.net.named_parameters():
                if v.requires_grad:
                    assert v.grad is None and torch.equal(v.detach().cpu(),expected.pop(k))
            assert not expected
            assert verify(r,[table[k]for k in steps[0]])<.025
            if name.startswith('old'):
                trace=t.learn(r,base,order,b)
                t.check(b,base,order,trace)
            else:
                trace=design.loss.learn(r,table,steps,b,info)
                design.loss.check(b,table,steps,trace,info,budget)
            output=main/(str(i)+'_'+name+'.safetensors')
            stamp=save(r,output)
            refs[name]=output;checks[name]=trace
            result[name]=dict(trace=trace,weights=stamp)
            print(m,s,i+1,name,stamp[:12],round(time.monotonic()-tic,1),flush=True)
        stat={};unit=audit.dist(start,refs['original'])['l2']
        for left,right in itertools.combinations(refs,2):
            x=refs[left];y=refs[right]
            gaps=[abs(a['grad']-c['grad'])for a,c in zip(checks[left],checks[right],strict=True)]
            delta=audit.dist(x,y)
            stat[left+'-'+right]=dict(**delta,rel_update=delta['l2']/unit,first_grad=audit.first(gaps),max_grad=max(gaps))
        rows.append(dict(results=result,stat=stat,release=i+1,step_norm=unit))
        print('distances',i+1,{k:round(v['rel_update'],7)for k,v in stat.items()},flush=True)
    assert len(rows)==5
    f=OUT/m/s/(device+'_'+job+'.json')
    f.parent.mkdir(parents=True,exist_ok=True)
    assert not f.exists()
    print(put(f,dict(job=job,device=device,history=history,pins=sig,code=code,
          env=sha(main/'environment.json'),old=sha(reference/'trace.json'),compare=sha(d/'sealed.json'),rows=rows)))
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
