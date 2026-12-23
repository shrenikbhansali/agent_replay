"""Load the existing Phi and Mistral student configurations before creating a model or tokenizer."""
import os,sys,sqlite3
from pathlib import Path
import read1121 as f
from read1121 import maps,c,l
HERE=Path(__file__).resolve()
EXTRA=("phi14","ms24")
old=f.context
def full(m,s,a):
    maps.old.register(m)
    task,ref,proof,sig=old(m,s,a)
    if m in EXTRA:sig["files"].update({**maps.files(m),**c.pins([HERE])})
    return task,ref,proof,sig
def enable():
    for m in EXTRA:maps.old.register(m)
    assert set(EXTRA)<=set(l.MODELS)
    f.context=full
if __name__=="__main__":
    enable()
    name=sys.argv[1]
    if name=="report":
        import report1121
        report1121.main(*sys.argv[2:])
    else:
        assert sys.argv[3 if name=="verify" else 2] in EXTRA
        {"run":f.run,"verify":f.verify,"pre":f.pre}[name](*sys.argv[2:])
