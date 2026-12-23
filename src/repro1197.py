"""Make exactly repeated fits after selecting a deterministic GPU training configuration."""
import os,sys,sqlite3,json,gc
from pathlib import Path
from bxproof import ROOT,load,sha,freeze,tasks,confirm
from trace499 import hx,put
import student1186 as u
import shopnext1191 as v
from cxlearn938 import c
import cxlearn938 as l
from successor1168 import adapter_digest
PLAN=ROOT/'notes/1197_pre.md'
OUT=ROOT/'results/program/1197'
def setup(which):
    assert which in ('native','strict','math')
    if which!='native':
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        assert not torch.cuda.is_initialized()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        if which=='math':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
def configure(m):
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    l.MODELS=tuple(sorted(set(l.MODELS+(m,))))
def pins(m):
    return {**u.pins(m),**v.pins(m,'7928114'),
             **{str(f.relative_to(ROOT)):sha(f)for f in [PLAN,Path(__file__),ROOT/'src/bxproof.py',
                 Path(u.__file__),Path(v.__file__),Path(l.__file__)]}}
def sample(tk,task):
    if task=='alf':return u.dataset(tk,116801,'o37','cue','A','common','cue')
    assert task=='shop'
    return v.dataset(tk,'7928114','o37','A','cue','common','cue',119101)
def condition(task):
    return (116801,95)if task=='alf'else(119101,173)
def fit(node,m,task,setting):
    import torch
    seed,n=condition(task)
    node.mkdir()
    r=l.init(m,seed,node);tk=r.tok
    if task=='shop':r.budget={'qwen3':4096,'phi14':2688}.get(m,5120)
    elif m=='phi14':r.budget=2304
    rows,ds=sample(tk,task)
    assert ds['stats']['steps']==n
    before=adapter_digest(r)
    print(m,task,setting,n,ds['inputs'],before,flush=True)
    bill=l.train(r,rows)
    after=adapter_digest(r);assert before!=after
    assert torch.are_deterministic_algorithms_enabled()==(setting!='native')
    probes=[p for batch in rows for _,p,_,_ in batch][:32]
    outputs=c.greedy(r,probes,bs=16,cap=64,budget=16384)
    assert adapter_digest(r)==after
    info=dict(task=task,seed=seed,training=ds,budget=r.budget,before=before,after=after,
              bill=bill,probe=hx(probes),tokens=hx(outputs),mode=setting,device=torch.cuda.get_device_name(),
              flash=torch.backends.cuda.flash_sdp_enabled(),runtime=torch.version.cuda,
              efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
              deterministic=torch.are_deterministic_algorithms_enabled())
    put(node/'tokens.json',outputs)
    put(node/'fit.json',info)
    print(m,task,after,info['tokens'],bill['loss'][-1],flush=True)
def verify(node,m,task,setting):
    seed,n=condition(task)
    env=load(node/'environment.json')
    assert env['seed']==seed and env['model']==m and env['base']==load(ROOT/'env'/(m+'.json'))
    cfg=load(node/'fit.json')
    assert (cfg['task'],cfg['seed'],cfg['device'])==(task,seed,env['device'])
    assert cfg['mode']==setting and cfg['deterministic']==(setting!='native')
    if setting!='native':assert cfg['workspace']==':4096:8'
    tk=c.get_tokenizer(m)
    rows,ds=sample(tk,task)
    assert cfg['training']==ds and ds['stats']['steps']==n
    assert cfg['before']!=cfg['after']and cfg['bill']['lr']==.0001
    l.checkbill(cfg['bill'],rows)
    inputs=[p for batch in rows for _,p,_,_ in batch][:32]
    outputs=load(node/'tokens.json');size=len(tk)
    assert cfg['probe']==hx(inputs)and cfg['tokens']==hx(outputs)and len(outputs)==32
    for y in outputs:
        assert len(y)<=64 and (len(y)==64 or y[-1]==tk.eos_token_id)and tk.eos_token_id not in y[:-1]
        assert all(isinstance(i,int)and 0<=i<size for i in y)
def run(args,job,check):
    m,setting,repeat=args;node=OUT/job
    assert repeat in ('a','b','c','d')and setting in ('native','strict','math')
    if not check:setup(setting)
    configure(m);lock=pins(m)
    if not check:node.mkdir(parents=True)
    else:
        orig=load(node/'complete.json')
        assert orig['args']==args and orig['pins']==lock and orig['job']==job
        assert all(sha(node/f)==v for f,v in orig['digests'].items())
    parts={};files=[]
    for i,task in enumerate(('alf','shop')):
        path=node/task
        if not check:
            import torch
            fit(path,m,task,setting)
            gc.collect();torch.cuda.empty_cache()
        else:verify(path,m,task,setting)
        data=load(path/'fit.json')
        parts[task]={k:v for k,v in data.items()if k!='bill'}
        parts[task]['bill']=hx(data['bill'])
        files.extend(task+'/'+f for f in ('fit.json','tokens.json','environment.json'))
        if i==0:
            if not check:put(node/'environment.json',load(path/'environment.json'))
            assert load(node/'environment.json')==load(path/'environment.json')
            files.append('environment.json')
    assert pins(m)==lock
    rec=dict(job=job,args=args,metrics=parts,pins=lock,digests={f:sha(node/f)for f in files})
    if check:
        assert orig==rec and os.environ['SLURM_JOB_ID']!=job
        freeze(node/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(node/'complete.json')))
    else:freeze(node/'complete.json',rec)
def collect(name,tags):
    data={};base={};status={}
    for task in tasks(tags,'repro1197'):
        info,rec=confirm(OUT,task);m,setting,rep=task['args']
        assert info['args']==task['args']and pins(m)==info['pins']
        for env,x in rec['score'].items():
            record=(x['training'],x['probe'],x['budget'],x['before'],x['device'])
            assert record==base.setdefault((env,m),record)
            key='/'.join((env,m,setting))
            assert rep not in data.setdefault(key,{})
            data[key][rep]=dict(job=task['job'],receipt=rec['check'],**x)
    for key,group in data.items():
        if len(group)<2:continue
        status[key]={k:len(set(x[k]for x in group.values()))for k in ('after','bill','tokens')}
        print(key,len(group),status[key],flush=True)
    assert status
    freeze(OUT/(name+'.json'),dict(sources=pins('o37'),groups=data,counts=status))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    elif op=='collect':collect(sys.argv[2],sys.argv[3:])
    else:raise ValueError(op)
