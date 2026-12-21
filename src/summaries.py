"""Rebuild previously defined tables once all relevant GPU results are complete."""
from stats_io import *
import subprocess
files=['route','order','practice','threshold']
for name in files:
    print(name)
    src=ROOT/'src'/(name+'_stats.py')
    print(digest(src))
    log=ROOT/'logs'/(name+'_final.txt')
    with log.open('w') as f:
        subprocess.run([sys.executable,str(src)],check=True,stdout=f)
    print(log.name,digest(log))
