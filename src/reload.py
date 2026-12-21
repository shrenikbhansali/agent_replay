"""Restoring an adapter through a preallocated float32 slot avoids BF16 load quantization."""
from pathlib import Path
import numpy as np

def restore(reader,path,as_initial=False):
    import torch
    from peft import get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    path=Path(path)/'adapter'/'adapter_model.safetensors'
    state=load_file(str(path),device='cuda')
    set_peft_model_state_dict(reader.net,state)
    check=get_peft_model_state_dict(reader.net)
    assert set(check)==set(state)
    assert all(check[k].dtype==state[k].dtype and torch.equal(v,check[k]) for k,v in state.items())
    if as_initial:reader.initial=[v.detach().clone() for v in reader.params]
    reader.net.eval()

def verify(reader,path,t,batches,key='fixed',tol=1e-5):
    pred=reader.predict(batches)[:,1]
    ref=np.load(path/f'probabilities_{t}.npz')[key]
    diff=float(abs(pred-ref).max())
    assert diff<tol,(path,t,diff)
    return diff
