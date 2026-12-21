"""Run a finite list of archive consistency checks on a CPU allocation."""
import sqlite3,sys,os,subprocess,hashlib
from pathlib import Path
SCRIPTS={'813':'serve813.py','819':'replay819.py'}
def check(items):
    assert 1<=len(items)<=8
    for raw in items:
        key,j,*args=raw.split(',')
        assert key in ('813','819') and j.isdigit() and len(args)==2 and args[0]in ('olmo1','olmo7')
        p=Path(__file__).parent/SCRIPTS[key]
        before=hashlib.sha256(p.read_bytes()).hexdigest()
        print('validate',j,p.name,args,before,flush=True)
        subprocess.run([sys.executable,str(p),'verify',j,*args],check=True)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==before
    print('completed',len(items),flush=True)
if __name__=='__main__':os.umask(0o077);check(sys.argv[1:])
