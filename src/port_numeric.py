"""Reconstruct 8562Y+ processor dispatch on separate CPUs. Preserve every source and tolerance."""
import os,sys,runpy
from pathlib import Path
assert sys.argv[1] in ('auto','prescott','cooperlake','skylakex')
assert sys.argv[2] in ('port_tracecheck','port_batch','port_grade')
os.environ['OPENBLAS_VERBOSE']='2'
if sys.argv[1]!='auto':os.environ['OPENBLAS_CORETYPE']=sys.argv[1].upper()
import numpy as np
os.environ.pop('OPENBLAS_CORETYPE',None)
print('processor',next(x.strip()for x in Path('/proc/cpuinfo').read_text().splitlines()if x.startswith('model name')),flush=True)
sys.argv=[str(Path(__file__).with_name(sys.argv[2]+'.py'))]+sys.argv[3:]
runpy.run_path(sys.argv[0],run_name='__main__')

