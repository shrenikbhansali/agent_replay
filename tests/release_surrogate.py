"""Small checks using only cohort 69 and synthetic all-Y outcomes."""
from release_report import *

if __name__=='__main__':
    r=io.csv_rows(io.RES/'cohort/cases_7.csv')[0]
    r.update(identifiers(0),branch=0,update=SNAPS[0])
    print(evaluate(100,r,4096)[-1])
    counts=[0,3000,0,1500,0,44900,0,600]
    r.update({f'n{v:03b}':c for v,c in enumerate(counts)})
    r.update(m=50000,T1=4500,T2=47900,U1=0,U2=0)
    print(evaluate(101,r,4096)[-1])
