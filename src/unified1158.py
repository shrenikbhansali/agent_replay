"""Isolated recent-transformers overlay for a pinned text-only Gemma 4 comparison."""
import sqlite3,sys,os,tempfile,zipfile,random,json,time
from pathlib import Path
from types import SimpleNamespace
import student1154 as s
from student1154 import ROOT,sha
PKG=ROOT/'.bench/ax1158'
MODEL='gemma412'
def overlay(path):
    lines=(PKG/'SHA256SUMS').read_text().splitlines()
    assert len(lines)==8
    for line in lines:
        digest,file=line.split()
        assert Path(file).name==file and sha(PKG/file)==digest
        with zipfile.ZipFile(PKG/file)as z:z.extractall(path)
    sys.path.insert(0,path)
def tokenizer(m):
    from transformers import AutoTokenizer
    assert m==MODEL
    tk=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),local_files_only=True,trust_remote_code=False)
    assert tk.convert_tokens_to_ids('<turn|>')==106
    tk.eos_token='<turn|>'
    assert tk.eos_token_id==106
    return tk
def readout(r,h):
    return (r.net.get_base_model().lm_head(h)/30.).tanh()*30.
def init(m,seed,d,rank=8):
    import torch,peft,transformers,numpy as np,platform
    import cxlearn938 as l
    from transformers import Gemma4UnifiedForConditionalGeneration
    from peft import LoraConfig,get_peft_model,TaskType
    from lmcore import ADAPTERS
    started=time.monotonic()
    assert m==MODEL
    torch.set_num_threads(2)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    tk=tokenizer(m)
    meta=json.loads((ROOT/'env'/(m+'.json')).read_text())
    for fn,v in meta['files'].items():assert (ROOT/'models'/m/fn).stat().st_size==v['bytes']
    base,loading=Gemma4UnifiedForConditionalGeneration.from_pretrained(str(ROOT/'models'/m),local_files_only=True,
        trust_remote_code=False,dtype=torch.bfloat16,use_safetensors=True,attn_implementation='sdpa',device_map={'':0},output_loading_info=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):assert not loading.get(k),str(loading)[:500]
    assert base.config.text_config.final_logit_softcapping==30
    base.config.use_cache=False;base.config.text_config.use_cache=False
    cfg=LoraConfig(task_type=TaskType.CAUSAL_LM,r=rank,lora_alpha=rank*2,lora_dropout=0.,target_modules=ADAPTERS['full'],bias='none')
    net=get_peft_model(base,cfg);net.eval()
    params=[p for p in net.parameters()if p.requires_grad]
    assert params and all(p.dtype==torch.float32 and p.is_cuda for p in params)
    assert all('language_model' in k for k,p in net.named_parameters()if p.requires_grad)
    r=SimpleNamespace(tok=tk,decoder=base.model,net=net,params=params,name=m,scale=1.,opt=None,budget=2620)
    text='Test. Write one command.'
    z=l.tokenize(tk,[[('sample',text,'go to desk 1',1.)]])[0][0]
    ids=torch.tensor([z[1]+z[2][:-1]],device='cuda')
    with torch.no_grad():
        ref=net(input_ids=ids,use_cache=False).logits[0,-6:]
        chk=readout(r,r.decoder(input_ids=ids,use_cache=False).last_hidden_state[0,-6:])
        err=float((ref.float()-chk.float()).abs().max())
        assert err<.25 and torch.isfinite(chk).all(),err
    setup=dict(model=m,base=meta,device=torch.cuda.get_device_name(),torch=torch.__version__,
               transformers=transformers.__version__,peft=peft.__version__,python=platform.python_version(),
               seed=int(seed),rank=rank,trainable=sum(z.numel()for z in params),max_logit_diff=err,
               load_s=time.monotonic()-started,stop=tk.eos_token_id,template=l.chat(tk,text),thinking=False,softcap=30)
    l.put(d/'environment.json',setup,True)
    print('loaded',m,setup['device'],setup['trainable'],err,setup['load_s'])
    return r
def configure():
    import cxlearn938 as l
    l.c.get_tokenizer=tokenizer;l.init=init;l.readout=readout
    s.MODELS=s.MODELS+(MODEL,)
    pins=s.pins
    def addpins(*args):
        return dict(pins(*args),**{'src/unified1158.py':sha(Path(__file__)),'wheels':sha(PKG/'SHA256SUMS')})
    s.pins=addpins
    return l
def main():
    with tempfile.TemporaryDirectory()as tmp:
        overlay(tmp);l=configure()
        if sys.argv[1]=='cpu':
            import peft,transformers,torch
            from transformers import Gemma4UnifiedForConditionalGeneration
            tk=tokenizer(MODEL)
            print(transformers.__version__,peft.__version__,torch.__version__)
            print(l.chat(tk,'Test.')[-120:])
            for mode in ('hash','memory','visible'):print(mode,s.dataset(tk,115401,mode)[1])
        elif sys.argv[1]=='check':s.run(sys.argv[3:],sys.argv[2],True)
        elif sys.argv[1]=='smoke':
            r=init(MODEL,115401,Path(tmp))
            rows,_=s.dataset(r.tok,115401,'memory')
            bill=l.train(r,rows[:3]);print(bill['loss'])
            print([l.c.decoded(r.tok,y)for y in l.generate(r,[x[1]for x in rows[3]],cap=20)])
        else:
            assert sys.argv[1]=='run'
            s.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
if __name__=='__main__':main()
