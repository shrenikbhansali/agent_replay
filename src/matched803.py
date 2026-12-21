"""Re-use the exact checkpoint protocol of 784 with paired updates at one step."""
import sqlite3,sys,os,subprocess
from types import SimpleNamespace
import paired802 as design
import copy784 as previous
import joint674
from paired802 import ref,prev,fit,ROOT,Path,hx,sha,put,load,config,lib,choose,t,panel,gen,CAP,loss,ARMS
from joint674 import view
OUT=ROOT/'results/program/803'
dest=view(previous.dest,OUT=OUT)
weight=previous.weight
def folder(a,j):return ROOT/'runs'/('_'.join(['matched803',a.m,a.order,a.copy,j]))
def pins(a):
    p=view(previous.pins,design=design)(a)
    for item in map(Path,[__file__,joint674.__file__,previous.__file__]):
        p['files'][str(item.resolve().relative_to(ROOT))]=sha(item)
    return p
origin=view(previous.origin,folder=folder,pins=pins)
access=view(previous.access,dest=dest,origin=origin)
def paired(r,table,steps,a,info):
    import torch
    assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
    assert not getattr(r.net.config,'attention_dropout',0.)
    assert 'H100' in torch.cuda.get_device_name(0)
    print('verified training dropout zero',torch.cuda.get_device_name(0),flush=True)
    trace=loss.learn(r,table,steps,a,info)
    assert len(trace)==32
    return trace
def checked(a,table,steps,trace,info,budget):
    loss.check(a,table,steps,trace,info,budget)
    for step,(count,lr,predicted,expected)in zip(trace,budget['checks'],strict=True):
        assert count==step['out']and lr==step['lr']and abs(predicted-expected)<1e-8
        assert len(step['keys'])==8
run=view(previous.run,config=config,pins=pins,design=design,dest=dest,folder=folder,origin=origin,access=access,
         loss=SimpleNamespace(learn=paired,check=checked))
def batch(mode,*args):
    assert mode in ('train','verify')
    if mode=='verify':parent,*args=args
    m,s,codes=args
    assert set(codes)<=set(ARMS)and len(codes)==len(set(codes))>0
    tag=sha(Path(__file__))
    for v in codes:
        print(mode,m,s,v,tag,flush=True)
        subprocess.run([sys.executable,__file__,'one',mode,*([parent]if mode=='verify'else []),m,s,v],check=True)
        assert tag==sha(Path(__file__))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='one':run(*sys.argv[2:])
    else:batch(*sys.argv[1:])
