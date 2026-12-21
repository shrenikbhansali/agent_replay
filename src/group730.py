"""Bundled SGD scores. A fresh process initializes every checkpoint and checks its provenance."""
import os,sys,subprocess,hashlib
from pathlib import Path
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('score','verify')
    ref=[args.pop(0)]if mode=='verify'else []
    m,o,arms=args
    assert m in ('olmo7','olmo1')and o in '12345'and len(o)==1
    assert arms and all(x in 'AMN'for x in arms)and len(set(arms))==len(arms)
    source=Path(__file__).resolve().with_name('trie730.py')
    stamp=hashlib.sha256(source.read_bytes()).hexdigest()
    for v in arms:
        print(mode,m,o,v,stamp,flush=True)
        subprocess.run([sys.executable,str(source),mode,*ref,m,'sgd',o,v],check=True)
        assert stamp==hashlib.sha256(source.read_bytes()).hexdigest()
