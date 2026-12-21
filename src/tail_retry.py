"""Reproduce the threshold-game calculation using the HiGHS IPM solver.

This wrapper changes the numerical LP algorithm only. The terminal dominance
check, priors and forward and backward evaluations are in tail_game.
"""
import sys
import tail_game as g

solve=g.linprog
def ipm(*args,**kw):
    kw['method']='highs-ipm'
    kw['options'].update(ipm_optimality_tolerance=1e-10,time_limit=420)
    return solve(*args,**kw)

if __name__=='__main__':
    g.linprog=ipm
    g.run(*map(int,sys.argv[1:4]),sys.argv[4] if len(sys.argv)>4 else 'all')

