"""Paired 13B diagnostics. Separate design and grade processes for both studies."""
from pathlib import Path
import subprocess,sys,hashlib
if __name__=='__main__':
    for check,assess in [('measure416','outcome416'),('decide417','grade417')]:
        for stage in (check,assess):
            f=Path(__file__).with_name(stage+'.py')
            print(stage,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
            subprocess.run([sys.executable,str(f),'13'],check=True)

