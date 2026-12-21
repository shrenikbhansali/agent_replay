"""Offline, single-accelerator worker for 74. No CPU reference values."""
from migration import *
from lmcore import make_run,meta,seed_all,now
import argparse,subprocess,platform
import torch
import transformers
from transformers import AutoModelForCausalLM,AutoTokenizer


def config(a):
    assert digest(plan(a.stage))==a.signature
    request=load(plan(a.stage));launch=load(plan('screen'))
    assert launch['plan']==digest(PLAN)
    if a.stage!='screen':
        assert request['launch']==digest(plan('screen'))
        if a.stage=='verify':assert request['estimates']==digest(BASE/'estimates.csv')
    for f,h in launch['code'].items():assert digest(ROOT/'src'/f)==h,f
    label=MODELS[a.side]
    manifest=ROOT/'env'/(label+'.json')
    assert launch['models'][label]==digest(manifest)
    for file,rec in load(manifest)['files'].items():
        assert (ROOT/'models'/label/file).stat().st_size==rec['bytes']
    return request,launch


class Engine:
    def __init__(self,side,launch):
        self.name=MODELS[side];self.launch=launch
        self.side=side
        path=ROOT/'models'/self.name
        self.man=load(ROOT/'env'/(self.name+'.json'))
        print('load',self.name,torch.cuda.get_device_name(),flush=True)
        start=now()
        self.tok=AutoTokenizer.from_pretrained(str(path),trust_remote_code=False,local_files_only=True)
        self.net=AutoModelForCausalLM.from_pretrained(str(path),trust_remote_code=False,local_files_only=True,
                    dtype=torch.bfloat16,attn_implementation='sdpa',weights_only=True,use_safetensors=True).to('cuda').eval()
        assert self.net.lm_head.bias is None
        self.W=self.net.lm_head.weight.detach().float().contiguous()
        self.load=now()-start
        print('loaded',round(self.load,3))

    def attach(self,t):
        self.t=t
        assert digest(folder(t)/'tokens.json')==self.launch['tokens'][t]
        z,info=get_tokens(t)
        assert self.tok.pad_token_id==info['pad'] and self.tok.eos_token_id==info['eos']
        for f,h in info['files'].items():assert self.man['files'][f]['sha256']==h
        self.z=z;self.info=info
        self.gen=t>=2
        self.letters=torch.as_tensor(z['letters'],device='cuda')
        self.width=int(64*((max(z['lens'])+63)//64))
        self.totals={s+k:0 for s in ['','control_'] for k in
                     ['n','tokens','padded','slots','generated','decode_slots','tied','no_number','no_marker','limit','seconds']}
        self.totals.update(ctrl_grade_diff=0,ctrl_token_diff=0,ctrl_logit_diff=0.)

    def forced(self,ix,width,b):
        z=self.z
        x=np.zeros((b,width),np.int64)
        u=min(width,z['tokens'].shape[1]);size=len(ix)
        x[:size,:u]=z['tokens'][ix,:u]
        pos=np.zeros(b,np.int64);pos[:size]=z['lens'][ix]-1
        h=self.net.model(input_ids=torch.as_tensor(x,device='cuda'),use_cache=False).last_hidden_state
        scores=h[torch.arange(b,device='cuda'),torch.as_tensor(pos,device='cuda')].float()@self.W.T
        v=scores[:,self.letters]
        logits=v[:size].cpu().numpy()
        assert np.isfinite(logits).all()
        valid=np.arange(len(LETTERS))[None,:]<z['choices'][ix,None]
        masked=np.where(valid,logits,-np.inf)
        ids=np.argmax(masked,axis=1)
        ties=(masked==masked.max(axis=1,keepdims=True)).sum(1)>1
        hashes=np.array([str(v) for v in ids])
        return dict(pred=hashes,tok=hashes,logits=logits,tie=ties),0

    def generate(self,ix,width,b):
        rows=len(ix);z=self.z;pad=self.info['pad'];eos=self.info['eos']
        ids=np.full((b,width),pad,dtype=np.int64)
        mask=np.zeros_like(ids)
        for i,j in enumerate(ix):
            d=z['lens'][j]
            ids[i,-d:]=z['tokens'][j,:d];mask[i,-d:]=1
        # Duplicate a real model input on unscored padding slots. Its tokens
        # are charged in the physical compute ledger, never used as grades.
        if rows<b:ids[rows:]=ids[:1];mask[rows:]=mask[:1]
        seq=self.net.generate(input_ids=torch.as_tensor(ids,device='cuda'),
                   attention_mask=torch.as_tensor(mask,device='cuda'),max_new_tokens=LIMIT,
                   num_beams=1,do_sample=False,use_cache=True,pad_token_id=pad,eos_token_id=eos)
        out=seq[:rows,width:].cpu().numpy().astype(np.int32)
        assert out.ndim==2 and out.shape[1]<=LIMIT
        n=np.array([int(np.argmax(q==eos))+1 if (q==eos).any() else len(q) for q in out],dtype=int)
        cut=np.asarray([not np.any(q==eos) for q in out],bool)
        saved=np.full((rows,LIMIT),pad,np.int32)
        toks=[];hashes=[]
        for i,q in enumerate(n):
            saved[i,:q]=out[i,:q];toks.append(out[i,:q].tolist());hashes.append(sha(out[i,:q]))
        text=self.tok.batch_decode(toks,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        pred,marked=zip(*(last_num(t) for t in text))
        info=dict(pred=np.asarray(pred),marked=np.asarray(marked),n_decode=n,limit=cut,
                  tok=np.asarray(hashes),completion=saved)
        return info,b*out.shape[1]

    def predict(self,ids,control=False):
        t0=now();amount=len(ids)
        assert amount>0
        lengths=self.z['lens'][ids]
        parts=[];indexes=[]
        widths=np.full(amount,self.width) if self.gen else np.maximum(2,(lengths+127)//128)*128
        tag='control_' if control else ''
        for width in sorted(set(widths.tolist())):
            b=32 if self.gen else min(64,16384//width)
            pool=np.flatnonzero(widths==width)
            for start in range(0,len(pool),b):
                pos=pool[start:start+b]
                ix=ids[pos]
                block,decode=(self.generate if self.gen else self.forced)(ix,width,b)
                parts.append(block);indexes.extend(pos.tolist())
                if self.gen:
                    self.totals[tag+'generated']+=int(block['n_decode'].sum())
                    self.totals[tag+'no_number']+=int(sum(x=='' for x in block['pred']))
                    self.totals[tag+'no_marker']+=int((~block['marked']).sum())
                    self.totals[tag+'limit']+=int(block['limit'].sum())
                else:self.totals[tag+'tied']+=int(block['tie'].sum())
                self.totals[tag+'n']+=len(ix)
                self.totals[tag+'tokens']+=int(lengths[pos].sum())
                self.totals[tag+'padded']+=int(b*width)
                self.totals[tag+'decode_slots']+=int(decode)
                self.totals[tag+'slots']+=int(b)
                if self.gen and not control and len(parts)%4==0:
                    print('decoded',len(indexes),amount,round(now()-t0,2))
        s=np.argsort(indexes)
        output={k:np.concatenate([part[k] for part in parts],axis=0)[s] for k in parts[0]}
        self.totals[tag+'seconds']+=now()-t0
        return dict(idx=ids,**output)

    def compare(self,expected):
        z=self.predict(expected['idx'],control=True)
        self.totals['ctrl_grade_diff']+=int(sum(z['pred']!=expected['pred']))
        self.totals['ctrl_token_diff']+=int(sum(z['tok']!=expected['tok']))
        if not self.gen:
            self.totals['ctrl_logit_diff']=max(self.totals['ctrl_logit_diff'],float(abs(z['logits']-expected['logits']).max()))
        print('controlled',len(expected['idx']),self.totals['ctrl_grade_diff'],
              self.totals['ctrl_token_diff'],self.totals['ctrl_logit_diff'])


def screen(task,engine,root):
    seq=schedule(task)['order']
    cmd=[sys.executable,'-u',str(ROOT/'src/migration_schedule.py'),str(task),str(root)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
    chunks=[];s=0
    try:
        while True:
            event=json.loads(proc.stdout.readline())
            if event['mode']=='stop':break
            assert event['mode']=='ask' and event['wave']==len(chunks) and event['K']==s
            rows=seq[s:s+event['size']]
            assert event['ids']==sha(rows)
            print('screen',task,len(chunks),'rows',s,len(rows),'hash',event['ids'][:14])
            x=engine.predict(rows)
            vals=x['pred'].tolist()
            packet=dict(wave=len(chunks),ids=event['ids'],pred=vals,sha=hpred(vals))
            print(json.dumps(packet),file=proc.stdin,flush=True)
            s+=len(rows)
            chunks.append(x)
        assert proc.wait(timeout=20)==0
        assert event['plan']['Y']==s and event['hash']==digest(root/'waves.jsonl')
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
    merged={k:np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    return merged,event['plan']


@torch.inference_mode()
def run(a):
    request,launch=config(a)
    seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    t0=now()
    label=runfile(a.stage,a.task,a.side,a.part)
    root=make_run(label,a,[*[ROOT/'src'/name for name in CODE if name!='lmcore.py'],PLAN])
    print(root,a)
    engine=Engine(a.side,launch)
    device=torch.cuda.get_device_name()
    meta(root/'environment.json',dict(model=engine.man,torch=torch.__version__,device=device,
        cuda=torch.version.cuda,transformers=transformers.__version__,python=platform.python_version(),numpy=np.__version__))
    files=[root/'environment.json',root/'hashes.json',root/'args.json']
    torch.cuda.reset_peak_memory_stats()
    info=[];decision={}
    if a.stage!='screen':
        req=restore(BASE/('verify.npz' if a.stage=='verify' else 'request.npz'),request['file'])
    for task in ([a.task] if a.task>=0 else range(len(TASKS))):
        key=f's{a.side}_t{task}_p{a.part}'
        if a.stage!='screen' and len(req[key])==0:continue
        engine.attach(task)
        if a.stage=='screen':
            assert a.side==a.part==0 and task==a.task
            out,decision=screen(task,engine,root)
            files.append(root/'waves.jsonl')
        else:
            if a.stage=='verify':
                ref={v:req[key+'_'+v] for v in ('idx','pred','tok')+(('logits',) if task<2 else ())}
                engine.compare(ref)
            out=engine.predict(req[key])
        z=out['idx'];assert len(z)==len(np.unique(z))==engine.totals['n']
        # Repeat in reverse order after all requested grade calls on this task.
        q=np.arange(min(len(z),8 if task>=2 else 24))[::-1]
        engine.compare({key:val[q] for key,val in out.items()})
        record=dict(task=task,dataset=TASKS[task],model=engine.name,device=device,stage=a.stage,
                    side=a.side,part=a.part,**engine.totals)
        print(record)
        info.append(record)
        f=root/f'out_{task}.npz'
        np.savez(f,**out);files.append(f)
    assert info
    footer=dict(stage=a.stage,task=a.task,side=a.side,part=a.part,request=a.signature,
                model=engine.name,device=device,decision=decision,compute=info,load_s=engine.load,
                peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=now()-t0,files={p.name:digest(p) for p in files})
    print(stamp(root/'done.json',footer))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('screen','review','verify'))
    for name in ['task','side','part']:parser.add_argument(name,type=int)
    parser.add_argument('signature')
    run(parser.parse_args())
