"""Keep the clock, two individual display rates, memory and labels fixed. Swap only their association."""
import sqlite3,os,sys
from types import SimpleNamespace as NS
import couple833 as src
from couple833 import ROOT,Path,sha,hx,put,load,panel,t,gen,config,ARMS,design
import joint674
import serve739 as prior
from joint674 import view
OUT=ROOT/'results/program/834'
def pins(a):
    p=src.pins(a.m)
    verify=src.loc(a.m)
    assert load(verify)['sig']==p
    for f in (verify,Path(src.__file__),Path(__file__),Path(prior.__file__),Path(joint674.__file__)):
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def folder(a,j):return ROOT/'runs'/('_'.join(['serve834',a.m,a.order,a.policy,j]))
dest=view(prior.dest,OUT=OUT)
origin=view(prior.origin,folder=folder,pins=pins)
access=view(prior.access,dest=dest,origin=origin)
def teach(r,table,steps,a):
    import torch
    assert 'H100'in torch.cuda.get_device_name(0)
    assert not any(isinstance(v,torch.nn.modules.dropout._DropoutNd)and v.p for v in r.net.modules())
    assert not getattr(r.net.config,'attention_dropout',0.)
    return t.learn(r,table,steps,a)
fit=NS(actor=t.actor,tokenizer=t.tokenizer,learn=teach,check=t.check)
run=view(prior.run,src=src,config=config,pins=pins,folder=folder,dest=dest,origin=origin,access=access,t=fit)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
