"""Test all versions independently in the exact prompt; no training or assumed causal mechanism."""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import csv
import gzip
from itertools import product
import json
import os
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'autoresearch'))
from optional.model import dev
from lab.worlds import prompt, outcome, forks, flat


def build_grid(seed):
    # Non-recentered pairs use held-out threshold values. Balance which slot is sufficient.
    out=[]
    for i,(base,edit) in enumerate(forks(seed+1000000,64)):
        low,high=sorted((edit[0].original,edit[0].latest))
        age=base[0].age
        assert low < age <= high
        for kind in ('audit','pending','new'):
            for a,b,c in product([low,high],repeat=3):
                out.append(replace(base[0],kind=kind,original=a,interim=b,latest=c))
    return out


def make_views(seed):
    orig=flat(flat(dev(seed,64,'repeat')))
    def resolve(o):
        value=o.original if o.kind=='audit' else o.latest
        return replace(o,original=value,interim=value,latest=value)
    solved=list(map(resolve,orig))
    assert [outcome(x) for x in orig]==[outcome(x) for x in solved]
    return dict(original=orig,resolved=solved,grid=build_grid(seed))


def analyze(grid, prob):
    ps=prob.reshape(-1,3,2,2,2)
    bits=np.indices((2,2,2))
    labels=np.array(list(map(outcome,grid))).reshape(ps.shape)
    rows=[]
    for j,kind in enumerate(('audit','pending','new')):
        z=ps[:,j]
        f=z>=.5
        y=labels[:,j]
        assert (y==bits[0 if j==0 else 2]).all()
        row={'kind':kind,'correct':(f==y).mean(),
             'agree_when_equal':((~f[:,0,0,0]).mean()+f[:,1,1,1].mean())/2,
             'pass_equal_pair':(~f[:,0,0,0]&f[:,1,1,1]).mean(),
             'pass_all':(f==y).all((1,2,3)).mean()}
        for k,name in enumerate(['original','interim','latest']):
            row['agree_'+name]=(f==bits[k]).mean()
            row['both_'+name]=(~np.take(f,0,k+1)&np.take(f,1,k+1)).mean()
            row['effect_'+name]=np.diff(z,axis=k+1).mean()
        rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    opt=p.parse_args()
    before=time.monotonic()
    import torch
    from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert (opt.path/'complete.txt').is_file()
    out=ROOT/'runs'/('probe2_'+opt.path.name+'_'+os.environ['SLURM_JOB_ID'])
    out.mkdir(parents=True,exist_ok=False)
    par=json.loads((opt.path/'natural-variable'/'args.json').read_text())
    seed=par['seed']
    model_path=par['model']
    views=make_views(seed)
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    tok.padding_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    choices=[tok.encode(t,add_special_tokens=False) for t in (' N',' Y')]
    assert [len(x) for x in choices]==[1,1]
    ids=[t[0] for t in choices]
    base=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,use_safetensors=True).to('cuda')
    base.config.use_cache=False
    base.eval()
    cache={}
    for k,v in views.items():
        cache[k]=[]
        with gzip.open(out/f'{k}_inputs.json.gz','wt') as f:json.dump([asdict(o) for o in v],f)
        for i in range(0,len(v),32):
            ts=tok([prompt(o) for o in v[i:i+32]],return_tensors='pt',padding=True,add_special_tokens=False)
            cache[k].append((ts.input_ids.cuda(),ts.attention_mask.cuda()))
    rows=[]
    output={}
    model=None
    for arm in ['base','natural-repeat','natural-variable','mixed-repeat','paired-repeat']:
        if arm=='base':net=base
        else:
            path=str(opt.path/arm/'adapter')
            if model is None:
                model=PeftModel.from_pretrained(base,path,adapter_name='default')
            weights=load_file(str(Path(path)/'adapter_model.safetensors'),device='cuda')
            set_peft_model_state_dict(model,weights,adapter_name='default')
            loaded=get_peft_model_state_dict(model,adapter_name='default')
            assert set(weights)==set(loaded)
            assert all(torch.equal(v,loaded[k]) for k,v in weights.items())
            net=model
        net.eval()
        probs={}
        with torch.inference_mode():
            for k,buf in cache.items():
                q=[]
                for tokens,mask in buf:
                    # Match the supplied evaluation including its attention mask and read position.
                    z=net(input_ids=tokens,attention_mask=mask,use_cache=False).logits
                    v=z[torch.arange(len(z),device=z.device),mask.sum(1)-1][:,ids].float()
                    q.append(v.softmax(-1)[:,1])
                probs[k]=torch.cat(q).cpu().numpy()
                output[arm+'_'+k]=probs[k]
        ref='traces_base.json' if arm=='base' else 'traces_128.json'
        orig=opt.path/('natural-repeat' if arm=='base' else arm)/ref
        prev=np.array([r['p'] for r in json.loads(orig.read_text())]).ravel()
        err=abs(prev-probs['original'])
        meta=dict(model=Path(model_path).name,seed=seed,target=par['target'],arm=arm,max_diff=err.max(),
                  mismatch=((prev>=.5)!=(probs['original']>=.5)).sum())
        for k in ('original','resolved'):
            pred=(probs[k]>=.5).reshape(64,2,8)
            y=np.array(list(map(outcome,views[k]))).reshape(64,2,8)
            hit=pred==y
            meta[k+'_joint']=hit[:,1].all(1).mean()
            meta[k+'_flip']=hit[:,:,1:3].all(1).mean()
            meta[k+'_edited_sensitive']=hit[:,1,1:3].mean()
        for row in analyze(views['grid'],probs['grid']):
            rows.append(dict(**meta,**row))
            print(dict(**meta,**row))
    assert max(r['max_diff'] for r in rows)<1e-5, 'Replay disagrees with recorded probabilities.'
    with (out/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out/'probabilities.npz',**output)
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.monotonic()-before,
        tokens=sum(int(mask.sum()) for buf in cache.values() for _,mask in buf)*5,
        peak=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),source=opt.path.name)))
    

if __name__=='__main__':main()
