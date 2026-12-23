"""Finite analysis stages. Submit after CPU verifiers with jobs/torchbig.sh."""
import sys,subprocess,json,os,hashlib
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
def call(name,*args):
    path=BASE/'src'/name
    print(name,*args,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    subprocess.run([sys.executable,'-B',str(path),*args],cwd=BASE,check=True)

def main(mode,tag):
    assert tag.isalnum()
    out=BASE/'results/program'
    if mode=='primary':
        assert len(list((out/'1154').glob('*/checked.json')))+len(list((out/'1157').glob('*/checked.json')))+len(list((out/'1161').glob('*/*/checked.json')))==76
        call('report1164.py',tag)
        call('scorecard1163.py',tag)
        call('deploy1160.py',tag)
        call('report1165.py','7903581',tag)
        call('recovery1165.py',tag)
    elif mode=='stream':
        call('report1166.py','--save')
    elif mode=='combined':
        assert len(json.loads((out/'1166/paired.json').read_text())['runs'])==20
        call('scorecard1163.py',tag)
        call('check_reader1163.py')
    else:raise ValueError(mode)

if __name__=='__main__':main(*sys.argv[1:])
