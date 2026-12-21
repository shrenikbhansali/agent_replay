"""Re-run the numerical exception with FP32 likelihoods for one cross-fitting fold only."""
import model432
from model432 import ROOT,read,write,sha,name,study,FOLDS
import sys,os
def run():
    import torch
    a=study('7','D',4322,'half')
    p=ROOT/'runs'/(name(a)+'_'+os.environ['SLURM_JOB_ID'])
    prior=ROOT/'runs'/(name(a)+'_7811457')/'f0'/'adapter.safetensors'
    assert prior.exists()and FOLDS[0]=='f0'
    source=ROOT/'src'/'precision450.py';policy=ROOT/'notes'/'450_precision.md'
    receipt=dict(wrapper=sha(source),spec=sha(policy),previous=sha(prior),gaps=[])
    old=model432.score
    def accurate(r,t):
        i=len(receipt['gaps'])
        if i>=3:return old(r,t)
        if i==0:
            receipt['new']=sha(p/'f0'/'adapter.safetensors')
            print('precision record',receipt,flush=True)
            (p/'precision450.py').write_bytes(source.read_bytes())
            (p/'precision450.md').write_bytes(policy.read_bytes())
        label='DMX'[i]
        bf=[x for x in list(r.net.parameters())+list(r.net.buffers())if x.dtype==torch.bfloat16]
        assert len(bf)>10 and all(not x.requires_grad for x in bf)
        mode=torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision('highest')
        try:
            for x in bf:x.data=x.data.float()
            z,tr=old(r,t)
            assert tr['gap']<.035
        finally:
            for x in bf:x.data=x.data.bfloat16()
            torch.set_float32_matmul_precision(mode)
        receipt['gaps'].append(dict(arm=label,gap=tr['gap'],cast=len(bf),dtype='float32'))
        print('precision scored',label,tr,flush=True)
        if i==2:print('precision verified',write(p/'precision.json',receipt),flush=True)
        return z,tr
    model432.score=accurate
    model432.run(a.s,a.arm,a.seed,a.way)
    assert read(p/'precision.json')==receipt
if __name__=='__main__':run()
