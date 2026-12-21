"""Three independently replayed learning conditions then the new trial and public rank fit."""
import os,sys,subprocess
from pathlib import Path
def run(*args):
    p=Path(__file__).resolve().parent
    print('packing',args,flush=True)
    subprocess.run([sys.executable,str(p/args[0]),*args[1:]],check=True)
if __name__=='__main__':
    s,k=sys.argv[1:]
    for v in 'DMF':run('replay448.py',s,v,k)
    run('trial448.py',s,k)
    run('rank448.py',s,k)
