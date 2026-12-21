"""413. Private evaluation only after all 16 agents freeze their predictions."""
from panel413 import setup,SIZE
from panelgrade import check,panelout,finish
from moregrade import calc
import sys
def run(s,k):
    a=setup(s,k)
    assert a.model==SIZE=='13'and a.s=='7'
    print('scale',s,k,'source collector',a.s)
    a=check(a)
    metrics=calc(a,panelout(a))
    finish(a,['moregrade','grade413','panel413','check413','scale413'],metrics)
if __name__=='__main__':run(*sys.argv[1:])
