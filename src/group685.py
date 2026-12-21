"""A finite declared group on one GPU with a new model load per fit."""
import os,sys,subprocess,hashlib
from pathlib import Path
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('train','verify')
    ref=[args.pop(0)]if mode=='verify'else []
    m,o,label=args
    assert label in ('D','R')
    source=Path(__file__).resolve().with_name('menu685.py')
    stamp=hashlib.sha256(source.read_bytes()).hexdigest()
    for cell in ['O'+label,'P'+label,'C'+label]+(['N']if label=='D'else []):
        print(mode,m,o,cell,stamp,flush=True)
        subprocess.run([sys.executable,str(source),mode,*ref,m,o,cell],check=True)
        assert stamp==hashlib.sha256(source.read_bytes()).hexdigest()
