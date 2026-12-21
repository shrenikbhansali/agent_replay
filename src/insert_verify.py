"""Compare two outward integer calculations and numerical risk values."""
from fractions import Fraction as F
import stats_io as io
import round_guarantees as rg
import math


def check(rule):
    a=io.csv_rows(io.RES/f'insertion/proof{rule}/certificate.csv')
    b=io.csv_rows(io.RES/f'insertion/second_{rule}/check.csv')
    assert len(a)==len(b)==50000
    g=F(int(a[0]['denominator']),int(b[0]['denominator']))
    assert g.denominator==1
    diffP=diffQ=diff=fee=0
    worst=other=F(0)
    for i,(u,v) in enumerate(zip(a,b),1):
        assert int(u['m'])==int(v['m'])==i
        error=lambda k:abs(int(u[k])-int(v[k])*int(g))
        diffP=max(diffP,error('P'));diffQ=max(diffQ,error('Q'))
        diff=max(diff,error('upper'));fee=max(fee,int(u['fee']),int(v['fee'])*int(g))
        worst=max(worst,F(int(u['upper']),int(u['denominator'])))
        other=max(other,F(int(v['upper']),int(v['denominator'])))
        assert F(int(u['denominator']),int(v['denominator']))==g
    denom=int(a[0]['denominator'])
    assert max(diffP,diffQ)<denom*1.e-7 and diff<denom*1.e-4
    assert max(worst,other)<(F(10001,10000) if rule==91 else F(5,4))
    numerical=io.csv_rows(io.RES/f'insertion/{rule}_grid.csv')
    for v in numerical:
        if v['method']=='insertion' and int(v['m'])>0:
            m=int(v['m'])
            u=a[m-1]
            assert float(v['worst'])<int(u['upper'])/denom+2e-11
            assert abs(float(v['Q'])*25000/m**2-int(u['Q'])/denom)<3.e-9
            assert float(v['P'])*25000/m**2<=int(u['P'])/denom+1.e-9
    two=rg.two_bound(50000,2,6,F(1,28),F(1,171))
    seq=rg.sequential_bound(50000,2,29,F(1,58))
    entry=max(a,key=lambda u:int(u['upper']))
    row=dict(rule=rule,m=entry['m'],t=entry['t'],main=str(worst),second=str(other),upper=float(worst),
          second_upper=float(other),max_diff_P=diffP/denom,max_diff_Q=diffQ/denom,max_diff=diff/denom,
          max_fee=fee/denom,lower2=str(two),lower2_dec=float(two),lower_seq=str(seq),lower_seq_dec=float(seq),
          gap_mse=float(two/worst),gap_rmse=math.sqrt(two/worst),vs_seq=float(worst/seq))
    print(row)
    return row


if __name__=='__main__':
    io.write('insertion/verified.csv',[check(i) for i in (88,91)])
