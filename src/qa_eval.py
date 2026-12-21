"""Blind local first-answer-token inference. Gold keys are never opened."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import time
import os
import platform
import numpy as np
import torch
import transformers
from transformers import AutoTokenizer,AutoModelForCausalLM
from lmcore import ROOT,meta,make_run,now,seed_all,sha
import qa_data as data


@torch.inference_mode()
def main(args):
    seed=101
    seed_all(seed)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    t0=now()
    name=args.model
    directory=ROOT/'models'/name
    out=make_run(f'qa_{name}_{args.order}',args,[__file__,data.__file__,ROOT/'src/stats_io.py'])
    print('run',out)
    info=json.loads((ROOT/'env'/f'{name}.json').read_text())
    for p,v in info['files'].items():assert (directory/p).stat().st_size==v['bytes']
    file=args.order+'.jsonl.gz'
    batch_hash=sha(data.DEST/file)
    assert batch_hash==json.loads((data.DEST/'hashes.json').read_text())[file]
    tok=AutoTokenizer.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False)
    rows=list(data.records(file))
    count=max(len(r['perm']) for r in rows)
    vocab=data.LETTERS[:count]
    letters=[tok.encode(k,add_special_tokens=False) for k in vocab]
    assert all(len(c)==1 for c in letters) and len(set(w[0] for w in letters))==len(letters)
    ids=[w[0] for w in letters]
    def chat(text):
        return tok.apply_chat_template([dict(role='user',content=text)],tokenize=False,add_generation_prompt=True)
    sample=chat(rows[0]['text'])
    suffix='<|assistant|>\n'
    assert sample.endswith(suffix)
    for k,ch in enumerate(vocab):
        assert tok.encode(sample+ch,add_special_tokens=False)==tok.encode(sample,add_special_tokens=False)+[ids[k]]
    # Batch the identical verbatim wrapper used by the model's template.
    tag='__INPUT_2318BY__'
    pre,post=chat(tag).split(tag)
    assert post.endswith(suffix) and sample==pre+rows[0]['text']+post
    assert all(chat(r['text'])==pre+r['text']+post for r in rows[::401])
    prompts=[pre+r['text']+post for r in rows]
    inputs=tok(prompts,add_special_tokens=False,return_attention_mask=False,verbose=False)['input_ids']
    for r,p,seq in zip(rows,prompts,inputs):
        r.pop('text')
        assert seq[-1]==inputs[0][-1]
        r['n_tokens']=len(seq)
        r['hash']=hashlib.sha256(np.array(seq,dtype='<i4').tobytes()).hexdigest()
    del prompts
    t1=now()
    print('inputs prepared',len(inputs),'longest',max(map(len,inputs)),'letter ids',ids,'seconds',round(t1-t0,3))
    base=AutoModelForCausalLM.from_pretrained(str(directory),local_files_only=True,trust_remote_code=False,
         weights_only=True,dtype=torch.bfloat16,use_safetensors=name in ('olmo1','olmo7'),
         attn_implementation='sdpa').to('cuda').eval()
    base.config.use_cache=False
    weight=base.lm_head.weight[ids].detach().float().contiguous()
    assert base.lm_head.bias is None
    t2=now()
    device=torch.cuda.get_device_name()
    print('loaded',device,round(t2-t1,3),'seconds')
    meta(out/'environment.json',dict(model=info,model_id=name,python=platform.python_version(),
         torch=torch.__version__,transformers=transformers.__version__,cuda=torch.version.cuda,gpu=device,
         numpy=np.__version__,seed=seed,input_sha256=batch_hash,template=[pre,post],labels=vocab,ids=ids,
         base='bf16 SDPA',readout='final real token and selected float32 decoder rows',
         ordering='original option indices, ties by displayed letter',worker_threads=torch.get_num_threads()))
    active=sorted([i for i,x in enumerate(inputs) if len(x)<=4096],key=lambda i:len(inputs[i]))
    batches=[]
    current=[]
    cap=24576 if name.startswith('olmo7') else 32768
    for i in active:
        length=len(inputs[i])
        if current and ((len(current)+1)*length>cap or len(current)>=256):
            batches.append(current)
            current=[]
        current.append(i)
    if current:batches.append(current)
    pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    def score(batch):
        lens=[len(inputs[i]) for i in batch]
        x=np.full((len(batch),max(lens)),pad,dtype=np.int64)
        for j,i in enumerate(batch):x[j,:lens[j]]=inputs[i]
        h=base.model(input_ids=torch.as_tensor(x,device='cuda'),use_cache=False).last_hidden_state
        rows_h=h[torch.arange(len(batch),device='cuda'),torch.as_tensor(lens,device='cuda')-1].float()
        return (rows_h @ weight.T).cpu().numpy()
    torch.cuda.reset_peak_memory_stats()
    counted=padded=ties=0
    for j,batch in enumerate(batches):
        logits=score(batch)
        assert np.isfinite(logits).all()
        if j==0:
            same=score(batch)
            diff=np.abs(same-logits).max()
            print('replay',len(batch),float(diff))
            assert np.array_equal(same,logits)
        for z,i in zip(logits,batch):
            r=rows[i]
            p=r['perm']
            n=len(p)
            idx=np.argsort(-z[:n],kind='stable')
            ties+=int(z[idx[0]]==z[idx[1]])
            r.update(logits=z[:n][np.argsort(p)].tolist(),ranking=[p[v] for v in idx],
                     top=p[idx[0]],margin=float(z[idx[0]]-z[idx[1]]))
        counted+=len(batch)
        padded+=len(batch)*len(inputs[batch[-1]])
        if j%50==0 or j+1==len(batches):print(j+1,'/',len(batches),counted,padded,'elapsed',round(now()-t2,2))
    t3=now()
    with gzip.GzipFile(str(out/'predictions.jsonl.gz'),'wb',mtime=0) as f:
        for r in rows:f.write((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode())
    results=dict(n=len(rows),included=len(active),omitted=len(rows)-len(active),ties=ties,
                 replay_rows=len(batches[0]),replay_max=float(diff),batches=len(batches),tokens=sum(len(inputs[i]) for i in active),
                 padded=padded,peak_mib=torch.cuda.max_memory_allocated()/2**20,prepare_s=t1-t0,
                 load_s=t2-t1,score_s=t3-t2,total_s=now()-t0,sha256=sha(out/'predictions.jsonl.gz'))
    meta(out/'done.json',results)
    print(results)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['olmo'+n+s for n in '17' for s in ['s','d','']])
    parser.add_argument('order',choices=data.ORDERS)
    main(parser.parse_args())
