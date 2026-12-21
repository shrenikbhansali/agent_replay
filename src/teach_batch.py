"""Finite independent evaluations. Run each in a fresh interpreter to align BLAS initialization."""
from pathlib import Path
import sys,subprocess
if __name__=='__main__':
    failures=[]
    for raw in sys.argv[1:]:
        m,a,p,d,c,x,s,t=raw.split(',')
        print('evaluating',raw,flush=True)
        proc=subprocess.run([sys.executable,str(Path(__file__).with_name('teach_grade.py')),m,a,p,d,c,x,t,'--seed',s])
        if proc.returncode:failures.append(raw)
    if failures:raise RuntimeError(failures)
