"""Independent, rational three-wave lower certificate via polynomial positivity.

Use only the proposed dual weights, not the lines or minima of floor_game.
After removing the denominator, all coefficients on each dyadic interval
are bounded with Bernstein polynomials. No library outside Python required.
"""
from math import comb
from pathlib import Path
from fractions import Fraction as R
import json

MINIMUM = {'0':2534891, '1/20':2503665, '1/10':2460544, '1/4':2275438,
           '1/2':1894291, '3/4':1578665, '1':1355865}


def expanded_bernstein(coefficients, left, right):
    """Power basis on the real line to Bernstein basis on [left,right]."""
    d = len(coefficients)-1
    powers = [sum(c*comb(i,j)*left**(i-j) for i,c in enumerate(coefficients)
                  if i >= j)*(right-left)**j for j in range(d+1)]
    return tuple(sum(powers[j]*R(comb(i,j),comb(d,j)) for j in range(i+1))
                 for i in range(d+1))


def certify(values, depth=0):
    if min(values) > 0:
        return 1, depth
    assert 0 < min(values[0], values[-1]) and depth < 40
    left, right = [], []
    while values:
        left.append(values[0])
        right.append(values[-1])
        values = [(a+b)/2 for a,b in zip(values,values[1:])]
    count1,d1 = certify(left,depth+1)
    count2,d2 = certify(right[::-1],depth+1)
    return count1+count2,max(d1,d2)


def independent(key, prop):
    # n=50,000, prices 1+1 on the old profile. A batch may buy single
    # old calls, partial profiles and/or current calls in any proportions.
    tau, r = R(key), R(prop['r'])
    c = 2*prop['alpha']+1
    assert c>1 and c%2==1 and 0<r<=R(2,3) and (not tau or r<R(2,3))
    d = tuple(R(i,10**8) for i in prop['numerators'])
    assert sum(d)==1 and min(d)>=0 and len(d)==13
    # For dense populations the quota buys exactly 16,666 profiles.
    w = d[0]*R(16666*49999,25000*33334)
    costs = R(25000,24999)
    if tau:
        costs += tau**2*(r/(1-r) + R(24,25000)*r/(2-3*r))
    beta = r*d[1]/costs
    # P for small m in units m^2 / N. Form from quota inequalities
    # after clearing the denominators, independently of envelope.py.
    f = [0,0]
    for m in range(2,13):
        rest = 25000-m
        b = 1 + R(25000*m,rest**2) + R(16666,25000*16665-16666)*(
            1+R(m*25000**2,rest**3))
        assert b>=1
        f.append(25000*d[m]/(m*m*b*(1+tau)**2))
    xcrit = [R(5*m-1,50000) for m in range(13)]
    cuts = [R(0)] + xcrit[2:] + [R(1)]
    total = depth = 0
    for j in range(13):
        for left,right in zip(cuts,cuts[1:]):
            p = [R(0)]*13
            p[0] = j*beta - w/2 - R(MINIMUM[key],10**6)
            for m in range(max(2,j+1),13):
                if xcrit[m]<=left and f[m]:
                    for i in range(m+1):
                        p[i] += (m-j)*f[m]*comb(m,i)*(-xcrit[m])**(m-i)
            while not p[-1]:
                p.pop()
            g = [x+y*R(c,25000) for x,y in zip([0]+p,p+[0])]
            g[0] += w*R((c-1)**2,c*c)
            k,h = certify(expanded_bernstein(g,left,right))
            total += k
            depth = max(depth,h)
    print(key, '>', R(MINIMUM[key],10**6), 'checked segments', total, 'depth', depth)


if __name__=='__main__':
    rules = json.loads((Path(__file__).resolve().parents[1]/
                        'results/floor/weights.json').read_text())
    assert set(rules)==set(MINIMUM)
    for key in MINIMUM:
        independent(key, rules[key])

