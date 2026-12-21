"""Execute a finite declared set of independent policies in one allocation. No state is shared."""
import os,sys,subprocess,hashlib
from pathlib import Path
if __name__=='__main__':
    os.umask(0o077)
    which,*args=sys.argv[1:]
    assert which in ('fit','verify')
    ref=args.pop(0)if which=='verify'else None
    m,o,*choices=args
    assert 1<=len(choices)==len(set(choices))<=4
    py=Path(__file__).resolve().with_name('train664.py')
    stamp=hashlib.sha256(py.read_bytes()).hexdigest()
    for code in choices:
        assert len(code)==2 and code[0]in 'VR' and code[1]in 'MLXSPTA'
        print(which,m,o,code,stamp,flush=True)
        subprocess.run([sys.executable,str(py),which]+([ref]if ref else [])+[m,o,code],check=True)
        assert hashlib.sha256(py.read_bytes()).hexdigest()==stamp
