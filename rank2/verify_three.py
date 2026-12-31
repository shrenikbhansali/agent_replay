"""Arithmetic for the GPQA report using only the rounded columns 29, 30, 31."""
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import json
import sys

if __package__:
    from .verify_sixteen import curve, require, v
else:
    from verify_sixteen import curve, require, v

def verify_identity():
    # The residual is (x_4 - x_3)/4960. Check every rank.
    for i in range(1, 33):
        weight = lambda k: Q(comb(32-i, k-1), comb(32, k))
        residual = weight(29)-3*weight(30)+3*weight(31)-weight(32)
        require(residual == Q((i == 4)-(i == 3), 4960), 'residual')
    return Q(1, 4960) + Q(7, 20000)

def read_report(columns):
    error = verify_identity()
    centers = [Q(a-3*b+3*c, 10000) for a,b,c in columns]
    ranking = sorted(range(len(centers)), key=lambda j: -centers[j])
    first, second = ranking[:2]
    lead = centers[first] - centers[second] - 2*error
    require(lead > 0, 'ambiguous')
    return dict(winner=first, closest_upper=second, centers_bp=[int(c*10000) for c in centers],
                error_pp=str(100*error), certified_pp=str(100*lead))

def main(store):
    panel, target = v.public_panel(store)
    v.released(panel,target)
    curves = [curve(panel,[row[2][j] for row in panel]) for j in range(13)]
    columns = [[round(10000*row[k-1]) for k in (29,30,31)] for row in curves]
    result = read_report(columns)
    for row,center in zip(curves,result['centers_bp']):
        require(abs(row[-1]-Q(center,10000)) <= verify_identity(), 'coverage')
    require(result['winner']==1 and curves[1][-1]*512==Q(493,2), 'archived winner')
    print(json.dumps(dict(printed_bp=columns,**result), indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]))
