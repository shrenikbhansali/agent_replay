"""348. Generate four proposals from public database documentation only."""
from drafts import ROOT,HOME,public,code
from types import SimpleNamespace
import sql_write as original
from lmcore import make_run
import sys
def label(m,k,n):return f'draft348_{m}_{k}of{n}'
def sources(m):return [*code(),ROOT/'src'/'sql_write.py',ROOT/'src'/'draftlm.py',ROOT/'env'/f'olmo{m}.json']
def run(m,k,n):
    public()
    args=SimpleNamespace(guide='public',model='olmo'+m,part=int(k),total=int(n),study=348,batch=64 if m=='7'else 96,
        toks=32768 if m=='7'else 49152,limit=160)
    original.prep=lambda *args:HOME
    original.make_run=lambda unused,x,files:make_run(label(m,k,n),x,sources(m))
    original.run(args)
if __name__=='__main__':run(*sys.argv[1:])
