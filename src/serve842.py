"""Fit and verify a fixed-token history in which only the ordering seen alongside examples changes."""
import sqlite3,sys,os
from joint674 import view
import place841 as src
from place841 import ROOT,Path,hx,sha,load,put,config,design,ARMS
import serve834 as equal
from serve834 import prior
OUT=ROOT/'results/program/842'
def pins(a):
    p=src.pins(a.m)
    verify=src.loc(a.m)
    assert load(verify)['sig']==p
    for f in (verify,Path(src.__file__),Path(__file__),Path(prior.__file__),Path(equal.__file__)):
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def folder(a,j):return ROOT/'runs'/('_'.join(['serve842',a.m,a.order,a.policy,j]))
dest=view(prior.dest,OUT=OUT)
origin=view(prior.origin,folder=folder,pins=pins)
access=view(prior.access,dest=dest,origin=origin)
run=view(prior.run,src=src,config=config,pins=pins,folder=folder,dest=dest,origin=origin,access=access,t=equal.fit)
if __name__=='__main__':os.umask(0o077);run(*sys.argv[1:])
