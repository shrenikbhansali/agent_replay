"""352. Generate two public proposals, one informed by an execution."""
from reviewdata import location,prepared,documents,parts,ROOT
from types import SimpleNamespace
import sys
def label(m,j,n):return f'review352_{m}_{j}of{n}'
def sources(m):return documents(m)+[ROOT/'src'/'reviewlm.py']
def run(m,j):
    import sql_write as original
    from lmcore import make_run
    prepared(m);n=parts(m)
    a=SimpleNamespace(study=352,guide='review',model='olmo'+m,total=n,part=int(j),batch=64 if m=='7'else 96,
                toks=32768 if m=='7'else 49152,limit=160)
    original.prep=lambda *args:location(m)
    original.make_run=lambda name,opt,docs:make_run(label(m,j,n),opt,sources(m))
    original.run(a)
if __name__=='__main__':run(*sys.argv[1:])
