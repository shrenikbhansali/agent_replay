"""Precision exception for full scoring, confined to the affected batch(es)."""
import model432,os,sys
from model432 import ROOT,read,write,sha,name,study,FOLDS
from schoollm import stepsizes
def run(s,arm,seed,way,context,prev):
    import torch
    a=study(s,arm,seed,way)
    p=ROOT/'runs'/(name(a)+'_'+os.environ['SLURM_JOB_ID'])
    previous=ROOT/'runs'/(name(a)+'_'+prev)
    assert FOLDS[-1]=='full' and previous.is_dir() and not (previous/'complete.json').exists()
    src=ROOT/'src'/'batch450.py';spec=ROOT/'notes'/'450_batch.md'
    receipt=dict(wrapper=sha(src),spec=sha(spec),previous=prev,context=context,batches=[])
    old=model432.score
    n=0
    def accurate(r,t):
        nonlocal n
        i=n;n+=1
        if i!=6+'DMX'.index(context):return old(r,t)
        if arm!='B':
            receipt['new']=sha(p/'full'/'adapter.safetensors')
            receipt['old']=sha(previous/'full'/'adapter.safetensors')
        print('precision record',receipt,flush=True)
        (p/'batch450.py').write_bytes(src.read_bytes())
        (p/'batch450.md').write_bytes(spec.read_bytes())
        left=sorted(t,key=lambda q:len(q[1])+len(q[2]))
        results={};log=[]
        while left:
            batch=next(stepsizes(left,tokens=14336))
            bf=[x for x in list(r.net.parameters())+list(r.net.buffers())if x.dtype==torch.bfloat16]
            assert len(bf)>10 and all(not x.requires_grad for x in bf)
            mode=torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision('highest')
            try:
                for x in bf:x.data=x.data.float()
                z,tr=old(r,batch)
                assert tr['gap']<.035
            finally:
                for x in bf:x.data=x.data.bfloat16()
                torch.set_float32_matmul_precision(mode)
            keys=[x[0]for x in batch]
            results.update(zip(keys,z));log.append(tr)
            receipt['batches'].append(dict(ids=keys,gap=tr['gap'],cast=len(bf),dtype='float32'))
            print('precision scored',len(keys),tr,flush=True)
            left=left[len(keys):]
            if not left:break
            try:
                z,tr=old(r,left)
            except AssertionError as ex:
                if not(ex.args and isinstance(ex.args[0],tuple)and len(ex.args[0])==2 and
                        ex.args[0][1]==left[0][0]and ex.args[0][0]>=.035):raise
                print('next gap exception',ex.args[0],flush=True)
                continue
            receipt['rest']=tr
            results.update(zip((x[0]for x in left),z));log.append(tr)
            break
        assert len(results)==len(t)
        info={k:sum(l[k]for l in log)for k in ('padded','rows','tokens','elapsed')}
        info['gap']=max(l['gap']for l in log)
        print('precision verified',write(p/'precision.json',receipt),flush=True)
        return [results[x[0]]for x in t],info
    model432.score=accurate
    model432.run(a.s,a.arm,a.seed,a.way)
    assert read(p/'precision.json')==receipt
if __name__=='__main__':run(*sys.argv[1:])
