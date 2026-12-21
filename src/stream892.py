"""Fit or reconstruct one complete 15-task sequence using the frozen 891 inputs."""
import sqlite3,os,sys,time,hashlib
import syntax891 as plan
from syntax891 import ROOT,Path,sha,hx,load,put,base,gen,panel,config
OUT=ROOT/'results/program/892'
def folder(a,j):return ROOT/'runs'/('_'.join(('stream892',a.m,a.order,a.arm,j)))
def dest(a):return OUT/a.m/a.order/a.arm
def signature(a):
    f=plan.path(a.m);sig=plan.files(a.m)
    assert load(f)['files']==sig
    for p in (Path(__file__),f):sig[str(p.resolve().relative_to(ROOT))]=sha(p)
    return dict(files=sig)
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json');env=load(d/'environment.json')
    assert z['job']==j and z['args']==vars(a)and z['pins']==signature(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')
    assert env['rank']==8 and env['seed']==a.seed and env['target']=='full'and env['model']==load(ROOT/'env'/(a.m+'.json'))
    assert z['outputs']==sha(d/'outputs.json')and z['adapter']==sha(d/'final.safetensors')
    assert len(z['bills'])==len(z['states'])==15 and 'H100'in z['device']
    return d,z
def access(a):
    f=dest(a)/'checked.json';r=load(f)
    d,z=origin(a,r['job'])
    assert r['cpu']!=r['job']and r['gpu']==sha(d/'sealed.json')and r['outputs']==sha(f.parent/'answers.json')
    return load(f.parent/'answers.json'),z,sha(f)
def fingerprint(r):
    import torch
    h=hashlib.sha256()
    for p in r.params:
        v=p.detach().cpu().contiguous()
        assert torch.isfinite(v).all()
        h.update(v.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def run(m,o,v,j=None):
    a=config(m,o,v);feed=j is None;job=os.environ['SLURM_JOB_ID']
    sig=signature(a);ref=load(plan.path(m));report=ref['orders'][o]
    seq=plan.order(o)
    tic=time.monotonic()
    if feed:
        import torch
        from schoollm import save,verify
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        device=torch.cuda.get_device_name(0);assert 'H100'in device
        j=job;d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig)
        r=base.actor(m,d,a.seed,a.lr);tr=r.tok;r.reset();r.net.eval()
        assert all(torch.equal(x,y)for x,y in zip(r.params,r.initial,strict=True))
        assert not any(isinstance(x,torch.nn.modules.dropout._DropoutNd)and x.p for x in r.net.modules())
        assert not getattr(r.net.config,'attention_dropout',0.)
        initial=fingerprint(r);states=[];traces={}
    else:
        d,z=origin(a,j);tr=panel.FixedSize(base.tokenizer(m))
        traces=load(d/'outputs.json');states=z['states'];initial=z['initial']
    ds=plan.make(tr)
    assert ds.info==ref['data']
    bills=[];answers={}
    for i,task in enumerate(seq):
        n=i+1;k=str(n);steps,stat=plan.stepplan(ds,o,i,v)
        assert stat['history']==report['arms'][v][i]and stat['shared']==report['shared'][i]
        if feed:
            r.net.eval()
            loss=verify(r,[ds.table[q]for q in steps[0]])
            trace=base.learn(r,ds.table,steps,a)
            r.net.eval();states.append(fingerprint(r))
            traces[k]=dict(check=loss,trace=trace)
        rec=traces[k];assert rec['check']<.025 and set(rec)==({'check','trace','raw'}if n in plan.READ and not feed else{'check','trace'})
        base.check(a,ds.table,steps,rec['trace'])
        for f in ('n','inp','out','padded'):assert stat['shared'][f]==sum(x[f]for x in rec['trace'])
        charge={}
        if n in plan.READ:
            messages,manifest=plan.questions(ds,seq,n)
            assert manifest==report['questions'][k]
            if feed:rec['raw']=gen.greedy(r,messages,cap=a.cap,budget=22528)
            raw=rec['raw'];assert raw.keys()==messages.keys()
            assert sum(x['tokens']for x in raw.values())==manifest['inputs']
            assert hx({q:t['digest']for q,t in raw.items()})==manifest['tokens']
            charge=dict(**manifest,outputs=sum(len(x['seq'])for x in raw.values()),
                        padded=sum(x['padded']+x['decwidth']for x in raw.values()))
            if not feed:
                answers[k]={}
                for q,txt in messages.items():
                    x=raw[q];word=gen.check(tr,txt,x,a.cap)
                    assert x['padded']+a.cap<=3950
                    answers[k][q]=dict(text=word,inp=x['tokens'],out=len(x['seq']),
                                     stop=int(x['seq'][-1]==tr.eos_token_id),support=ds.near[q[1:]])
        bills.append(dict(task=task,n=n,history=stat,charge=charge))
        print('fit'if feed else'checked',m,o,v,n,task,stat['shared']['n'],charge.get('n',0),round(time.monotonic()-tic,2),flush=True)
    assert set(traces)=={str(i+1)for i in range(15)} and len(set([initial]+states))==16
    assert sig==signature(a)
    if feed:
        z=dict(job=j,code=code,args=vars(a),pins=sig,device=device,initial=initial,states=states,bills=bills,
               env=sha(d/'environment.json'),outputs=put(d/'outputs.json',traces),adapter=save(r,d/'final.safetensors'),
               elapsed=time.monotonic()-tic,peak=torch.cuda.max_memory_allocated())
        print('sealed',put(d/'sealed.json',z),flush=True)
    else:
        tr.check()
        assert bills==z['bills']and len(answers)==2
        f=dest(a);f.mkdir(exist_ok=False,parents=True)
        print('verified',put(f/'checked.json',dict(job=j,cpu=job,gpu=sha(d/'sealed.json'),outputs=put(f/'answers.json',answers))),flush=True)
        assert access(a)[0]==answers
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
