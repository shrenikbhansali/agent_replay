"""Run fixed groups. Each sequential fit starts with its own initialized model and optimizer."""
import os,sys,subprocess,hashlib
from pathlib import Path
GROUPS={'main':('A','M','N'),'double':('A2','M2'),'warm':('AF','MF'),'base':('S','P'),'neighbors':('T','L')}
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('train','verify')
    ref=[args.pop(0)]if mode=='verify'else []
    m,o,label=args
    assert label in GROUPS
    source=Path(__file__).resolve().with_name('call690.py')
    stamp=hashlib.sha256(source.read_bytes()).hexdigest()
    for cell in GROUPS[label]:
        print(mode,m,o,cell,stamp,flush=True)
        subprocess.run([sys.executable,str(source),mode,*ref,m,o,cell],check=True)
        assert stamp==hashlib.sha256(source.read_bytes()).hexdigest()
