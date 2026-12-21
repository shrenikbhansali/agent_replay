"""One Slurm allocation, separate interpreter and sealed paper trail for each intervention."""
import sys,os,subprocess,hashlib
from pathlib import Path
GROUPS=dict(main=('M','A','B'),placebo=('U','V'),all=('M','A','U','V','B'))
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('train','verify')
    old=[args.pop(0)]if mode=='verify'else []
    m,cell=args
    src=Path(__file__).resolve().parent/'fork774.py'
    h=hashlib.sha256(src.read_bytes()).digest()
    for v in GROUPS[cell]:
        print(mode,m,v,h.hex(),flush=True)
        subprocess.run([sys.executable,str(src),mode,*old,m,v],check=True)
        assert hashlib.sha256(src.read_bytes()).digest()==h
