"""One process and artifact set per fit. Group only to limit scheduler overhead."""
import sys,os,subprocess,hashlib
from pathlib import Path
BLOCKS={v:(v,)for v in ('B','X1','Y1','X2','Y2','X3','Y3')}
BLOCKS.update({n:('X'+n,'Y'+n)for n in '123'})
BLOCKS.update(T=('X1','Y1','B'),U=('X1','Y1','X2','Y2','X3','Y3','B'))
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('train','verify')
    previous=[args.pop(0)]if mode=='verify'else []
    m,o,block=args
    src=Path(__file__).resolve().with_name('refit769.py')
    sig=hashlib.sha256(src.read_bytes()).hexdigest()
    for v in BLOCKS[block]:
        print(mode,m,o,v,sig,flush=True)
        subprocess.run([sys.executable,str(src),mode,*previous,m,o,v],check=True)
        assert hashlib.sha256(src.read_bytes()).hexdigest()==sig
