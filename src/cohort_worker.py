"""One offline GPU worker for study 69. No access to keys from model code."""
from cohort import *
import cohort
from lmcore import now,make_run,meta,seed_all
import argparse,platform,subprocess
import torch
import transformers
from transformers import AutoModelForCausalLM


def receipt(args):
    p=path(args.size)
    file=p/({'screen':'launch','review':'request','validation':'commit'}[args.stage]+'.json')
    assert digest(file)==args.signature
    plan=load(file)
    launch=load(p/'launch.json')
    assert launch['plan']==digest(PLAN) and launch['size']==args.size and launch['tokens']==digest(metadata(args.size))
    for fn,h in launch['code'].items():assert digest(ROOT/'src'/fn)==h,fn
    if args.stage=='screen':
        assert args.part in range(PANELS) and args.side==0
        assert vecsha(permutation(args.size,args.part))==launch['orders'][args.part]
    else:
        assert plan['launch']==digest(p/'launch.json') and plan['size']==args.size
        assert args.side in (1,2) if args.stage=='review' else args.side in (0,1,2)
        if args.stage=='validation':assert plan['estimates']==digest(p/'estimates.csv')
    return plan,launch


class Engine:
    def __init__(self,args,launch):
        self.size=args.size;self.side=args.side
        self.name=names(args.size)[args.side]
        self.man=load(ROOT/'env'/(self.name+'.json'))
        assert launch['models'][self.name]==digest(ROOT/'env'/(self.name+'.json'))
        folder=ROOT/'models'/self.name
        for file,v in self.man['files'].items():assert (folder/file).stat().st_size==v['bytes']
        self.z,self.info=get_tokens(args.size)
        self.lens=self.z['lens']
        for file,h in self.info['files'].items():assert self.man['files'][file]['sha256']==h
        print('loading',self.name,'on',torch.cuda.get_device_name())
        t=now()
        self.model=AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False,
                use_safetensors=any(k.endswith('.safetensors') for k in self.man['files']),
                weights_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        self.model.config.use_cache=False
        assert self.model.lm_head.bias is None
        self.w=self.model.lm_head.weight.detach().float().contiguous()
        self.letters=torch.as_tensor(self.z['letters'],dtype=torch.long,device='cuda')
        self.load=now()-t
        print('model loaded in',round(self.load,2))
        self.tot={q:0 for q in ['n','tokens','slots','padded','control','control_tokens','control_slots','control_padded','ties']}
        self.tot.update(max_error=0.,flips=0,elapsed=0.)
        self.checked=set()

    def block(self,ix,width,batch):
        n=len(ix);lens=self.lens[ix]
        assert 0<n<=batch and lens.max()<=width
        # Keep all tensor shapes fixed given the length group. Causal mask.
        x=np.zeros((batch,width),dtype=np.int64)
        u=min(width,self.z['tokens'].shape[1])
        x[:n,:u]=self.z['tokens'][ix,:u]
        pos=np.zeros(batch,dtype=np.int64);pos[:n]=lens-1
        h=self.model.model(input_ids=torch.as_tensor(x,device='cuda'),use_cache=False).last_hidden_state
        y=h[torch.arange(batch,device='cuda'),torch.as_tensor(pos,device='cuda')].float()@self.w.T
        z=y[:,self.letters]
        return z[:n].cpu().numpy(),(torch.logsumexp(z,-1)-torch.logsumexp(y,-1))[:n].cpu().numpy()

    def predict(self,ix,control=False,reverse=False):
        t=now()
        widths=np.maximum(2,(self.lens[ix]+63)//64)*64
        logits=np.empty((len(ix),2),np.float32)
        mass=np.empty(len(ix),np.float32)
        done=0
        for width in sorted(set(widths.tolist())):
            batch=min(128,24576//width)
            pool=np.flatnonzero(widths==width)
            if reverse:pool=pool[::-1]
            for off in range(0,len(pool),batch):
                positions=pool[off:off+batch]
                rows=ix[positions]
                z,q=self.block(rows,width,batch)
                logits[positions]=z;mass[positions]=q
                self.count(rows,width,batch,control)
                if not control and width not in self.checked:
                    length=min(16,len(rows))
                    a,b=self.block(rows[:length][::-1],width,batch)
                    self.compare(a,z[:length][::-1])
                    self.count(rows[:length],width,batch,True)
                    self.checked.add(width)
                done+=len(rows)
                if done//10000!=(done-len(rows))//10000:print('progress',done,len(ix),round(now()-t,1))
        assert done==len(ix) and np.isfinite(logits).all() and np.isfinite(mass).all()
        if len(mass):assert mass.max()<1.e-4
        if not control:self.tot['ties']+=int(np.count_nonzero(logits[:,0]==logits[:,1]))
        self.tot['elapsed']+=now()-t
        return dict(idx=ix,logits=logits,pred=logits.argmax(-1).astype(np.int8),mass=mass)

    def count(self,ix,w,b,control):
        t=self.tot
        t['control' if control else 'n']+=len(ix)
        p='control_' if control else ''
        t[p+'tokens']+=int(self.lens[ix].sum());t[p+'slots']+=b;t[p+'padded']+=b*w

    def compare(self,z,y):
        self.tot['max_error']=max(self.tot['max_error'],float(np.abs(z-y).max()))
        self.tot['flips']+=int(sum(z.argmax(-1)!=y.argmax(-1)))
        assert self.tot['max_error']<1.e-4 and self.tot['flips']==0,self.tot


def screen(engine,a,run):
    order=permutation(a.size,a.part)
    pieces=[]
    cmd=[sys.executable,'-u',str(ROOT/'src/cohort_schedule.py'),str(a.size),str(a.part),str(run)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    try:
        cursor=0
        while True:
            event=json.loads(proc.stdout.readline())
            if event['mode']=='stop':break
            assert event['mode']=='ask' and event['seen']==cursor and event['wave']==len(pieces)
            assert event['panel']==a.part and event['size']==a.size
            rows=order[cursor:cursor+event['n']]
            assert vecsha(rows)==event['ids']
            print('request',event['wave'],'rows',len(rows),'from',cursor,'left',event['left'],event['ids'][:12])
            result=engine.predict(rows)
            pieces.append(result)
            cursor+=len(rows)
            pred=result['pred']
            print(json.dumps(dict(ids=event['ids'],wave=event['wave'],pred=pred.tolist(),sha=vecsha(pred))),
                  file=proc.stdin,flush=True)
        assert proc.wait(timeout=15)==0
        assert cursor==event['plan']['Y'] and event['replay']==digest(run/'waves.jsonl')
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=10)
    receipt=event['plan']
    return {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]},receipt


@torch.inference_mode()
def work(a):
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    t0=now()
    plan,launch=receipt(a)
    files=[ROOT/'src'/f for f in launch['code'] if f!='lmcore.py']
    run=make_run(f'coh_{a.stage}_{a.size}_{a.side}_{a.part}',a,[*files,PLAN])
    print(run,vars(a))
    engine=Engine(a,launch)
    gpu=torch.cuda.get_device_name()
    meta(run/'environment.json',dict(model=engine.man,config=engine.info,args=vars(a),torch=torch.__version__,
         transformers=transformers.__version__,cuda=torch.version.cuda,python=platform.python_version(),
         gpu=gpu,numpy=np.__version__))
    torch.cuda.reset_peak_memory_stats()
    t1=now()
    files=[run/'environment.json',run/'hashes.json',run/'args.json']
    decision={}
    if a.stage=='screen':
        out,decision=screen(engine,a,run)
        files.append(run/'waves.jsonl')
    else:
        ref=path(a.size)/('request.npz' if a.stage=='review' else 'verify.npz')
        z=restore(ref,plan['file'])
        key=f's{a.side}_{a.part}'
        ix=z[key]
        assert len(ix)>0 and len(ix)==len(np.unique(ix))
        if a.stage=='validation':
            cix=z[key+'_ctrl'];target=z[key+'_expected']
            control=engine.predict(cix,control=True,reverse=True)
            engine.compare(control['logits'],target)
            print('cross-job control',len(cix),engine.tot['max_error'],engine.tot['flips'])
        out=engine.predict(ix)
    assert len(out['idx'])==engine.tot['n'] and len(out['idx'])==len(np.unique(out['idx']))
    files.append(run/'pred.npz')
    np.savez(files[-1],**out)
    finish=now()
    info=dict(name=engine.name,device=gpu,decision=decision,request=a.signature,
              stage=a.stage,size=a.size,side=a.side,panel=a.part,**engine.tot,
              load_s=engine.load,wall_s=finish-t0,inference_s=finish-t1,
              peak_mib=torch.cuda.max_memory_allocated()/2**20)
    print(info)
    print(signed(run,info,files))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['screen','review','validation'])
    p.add_argument('size',type=int,choices=SIZES)
    p.add_argument('side',type=int,choices=[0,1,2])
    p.add_argument('part',type=int)
    p.add_argument('signature')
    work(p.parse_args())
