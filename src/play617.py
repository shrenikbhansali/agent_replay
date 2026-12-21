"""Run the open or menu-constrained 609 evaluator using the two-segment full-supervision checkpoints."""
import sqlite3,sys,os,types
import full616 as weights
import direct609 as runner
from direct609 import ROOT,Path,hx,sha,put,load,panel,t,NS,lang,lib,pre
OUT=ROOT/'results/program/617'
def options(m,v,j,i,l,d):
    assert v in 'AF'and i=='6'and l=='0'
    return delegated_options(m,v,j,i,l,d)
def pin(a):
    s=delegated_pin(a)
    for p in (Path(runner.__file__),Path(__file__)):
        s['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return s
def folder(a,j):
    return ROOT/'runs'/('_'.join(['play617',a.m,a.v,a.source,str(a.release),a.language,a.decoder,j]))
def delegate():
    g=dict(vars(runner),train=weights,OUT=OUT,folder=folder,pin=pin,options=options)
    for name in ('run','origin','certified','dest','options','pin'):
        f=getattr(runner,name)
        new=types.FunctionType(f.__code__,g,f.__name__,f.__defaults__,f.__closure__)
        g['delegated_'+name if name in ('options','pin')else name]=new
    return g
code=delegate()
delegated_options=code['delegated_options']
delegated_pin=code['delegated_pin']
run=code['run']
certified=code['certified']
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
