"""Extract one simulator command from the first clause in a possibly longer answer."""
import open526 as src
from open526 import ROOT,Path,os,sys,sha,hx,put,re,json,panels
BASE=ROOT/'results/program/532'
PLAN=ROOT/'notes/532_pre.md'
def name(m):return 'clause532_'+m
def files():return [Path(__file__),PLAN,*src.files()]
def pins():return {str(k.relative_to(ROOT)):sha(k)for k in files()}
def first(s):
    cmd=src.command(s)
    return re.split(r'\s*(?:[,;.!?]|->|=>|→)\s*|\s+(?:and|then|before|after)\s+',cmd,1)[0].strip()or 'invalid 532'
def dec(s,r):return dict(action=first(s),rec=r)
def execute(m):
    orig=src.files
    src.name=name;src.files=lambda:[Path(__file__),PLAN,*orig()]
    src.dec=dec;src.main(m)
if __name__=='__main__':
    os.umask(0o077);execute(*sys.argv[1:])

