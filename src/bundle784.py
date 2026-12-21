"""Bundle short copy experiments but reset the process between them."""
import os,sys,hashlib,subprocess
from pathlib import Path
ARMS='BMAUVFPD'
if __name__=='__main__':
    os.umask(0o077)
    mode,*args=sys.argv[1:]
    assert mode in ('train','verify')
    prev=[args.pop(0)] if mode=='verify'else []
    m,s,codes=args
    assert set(codes)<=set(ARMS) and 1<=len(codes)==len(set(codes))
    src=Path(__file__).resolve().parent/'copy784.py'
    sha=lambda:hashlib.sha256(src.read_bytes()).hexdigest()
    before=sha()
    for v in codes:
        print(mode,m,s,v,before,flush=True)
        subprocess.run([sys.executable,str(src),mode,*prev,m,s,v],check=True)
        assert before==sha()
