"""Preserve one legal grid command on its own line, including 'toggle and go through'."""
import sqlite3
import interact536 as core
import check536 as validation
from open526 import command
from interact536 import ROOT,Path,sys,os,archive,state,hx,legal,load,sha
DOC=ROOT/'notes/536_parser.md'
previous=core.literal
basefiles=core.files
def files(m):return [Path(__file__),DOC,*basefiles(m)]
def literal(d,x,text):
    if d=='grid'and command(text)in x['menu']:return command(text)
    return previous(d,x,text)
def test(d):
    rows,doc=archive(d);n=changed=0
    for g in rows:
        for r in g['steps']:
            x=state(r['obs'],r['menu'],0,False)
            c=r['cmd'];n+=1
            assert literal(d,x,c)==c,(d,c,literal(d,x,c))
            changed+=int(previous(d,x,c)!=c)
    assert changed==(157 if d=='grid'else 0)
    print('roundtrip',d,n,changed,flush=True)
def prepare():
    core.files=validation.files=files
    core.literal=validation.literal=literal
def entry(mode,*args):
    prepare()
    if mode=='test':
        for d in core.BUDGET:test(d)
        return
    assert mode in ('read','grade')
    test(args[int(mode=='grade')])
    (core.run if mode=='read'else validation.run)(*args)
if __name__=='__main__':
    os.umask(0o077);entry(*sys.argv[1:])

