"""Test all WebShop receipts in a separate results folder and support temporary local staging."""
import bridge521 as base
from bridge521 import os,sys,hx,json,ROOT,Path,put,sha,load
import contextlib
import stage524 as private
OUT=private.DEST
PLAN=ROOT/'notes/524_pre.md'
PROOF=OUT/'verified.json'
def files():return [Path(__file__),Path(private.__file__),PLAN,*[k for k in base.files()if k.name not in ('stage524.py','site521.py')],ROOT/'src/site521.py',ROOT/'logs/fetch506.txt']
def pins():return {str(p.relative_to(ROOT)):sha(p)for p in files()}
def available():
    a=load(PROOF)
    assert a['pins']==pins()and a['n']==256 and sha(private.SPLIT)==a['split']==sha(base.SPLIT)
    return base.panels()
@contextlib.contextmanager
def shop():
    available()
    before=base.CODE
    base.CODE=Path(private.__file__)
    try:
        with base.shop()as s:yield s
    finally:base.CODE=before
def verify():
    base.CODE=Path(private.__file__)
    base.SPLIT=private.SPLIT;base.PROOF=PROOF;base.pins=pins
    base.verify()
if __name__=='__main__':
    os.umask(0o077);verify()
