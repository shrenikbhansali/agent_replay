"""305 | Select the NumPy kernel used in the corresponding 299 agent."""
import sys,os
def select():
    if len(sys.argv)<2 or sys.argv[1]not in ('1','7'):return
    prev=os.environ.get('OPENBLAS_CORETYPE')
    if sys.argv[1]=='7':os.environ['OPENBLAS_CORETYPE']='PRESCOTT'
    import numpy
    if prev is None:os.environ.pop('OPENBLAS_CORETYPE',None)
    else:os.environ['OPENBLAS_CORETYPE']=prev

