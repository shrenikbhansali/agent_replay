"""Exact offline checks for practice3.md. Public aggregates only, in pp."""
from fractions import Fraction as Q
from itertools import accumulate
from math import comb

T = 32
W = {k: [Q(comb(T-i, k-1), comb(T, k)) for i in range(1, T+1)]
     for k in range(1, T+1)}
# Multipliers in 1/10000 units, ordered F1,F16,F32,P16[,P32].
# UPPER and COARSE target K=1..32, NEGATIVE targets -F_K for K=13..19.
UPPER = [
    (10000,0,0,0), (8387,1328,-301,2421), (5032,2789,-614,4261),
    (2545,4067,-863,5086), (1136,5136,-1041,5167), (455,6039,-1159,4831),
    (163,6816,-1226,4308), (52,7494,-1248,3723), (15,8084,-1230,3137),
    (4,8593,-1172,2576), (1,9023,-1074,2050), (0,9375,-937,1562),
    (0,9648,-762,1113), (0,9844,-547,703), (0,9961,-293,332),
    (0,10000,0,0), (-115,9325,567,336), (-224,8586,1168,663),
    (-326,7798,1797,976), (-418,6976,2449,1264), (-497,6136,3118,1521),
    (-561,5292,3798,1739), (-611,4460,4484,1909), (-642,3656,5170,2024),
    (-650,2892,5851,2076), (-636,2185,6521,2057), (-600,1552,7175,1959),
    (-534,1004,7807,1773), (-442,560,8411,1493), (-186,201,9117,632),
    (0,0,9688,0), (0,0,10000,0),
]
COARSE = [
    (10000,0,0,0,0), (8387,1328,-301,4351,-1931), (5032,2789,-614,7582,-3321),
    (2545,4067,-863,8940,-3854), (1136,5136,-1041,8958,-3792), (455,6039,-1159,8258,-3427),
    (163,6816,-1226,7236,-2928), (52,7494,-1248,6131,-2408), (15,8084,-1230,5066,-1929),
    (4,8593,-1172,4082,-1506), (1,9023,-1074,3191,-1140), (0,9375,-937,2391,-828),
    (0,9648,-762,1677,-564), (0,9844,-547,1044,-341), (0,9961,-293,487,-155),
    (0,10000,0,0,0), (0,9297,664,0,171), (0,8531,1359,0,339),
    (0,7719,2078,0,498), (0,6875,2813,0,645), (0,6016,3555,0,776),
    (0,5156,4297,0,887), (0,4313,5031,0,974), (0,3500,5750,0,1032),
    (0,2734,6445,0,1059), (0,2031,7109,0,1048), (0,1406,7734,0,998),
    (0,875,8313,0,903), (0,453,8836,0,760), (0,156,9297,0,565),
    (0,0,9688,0,313), (0,0,10000,0,0),
]
NEGATIVE = [
    (-361,-11491,1443,973), (-241,-11098,1011,662), (-119,-10596,528,335),
    (0,-10000,0,0), (0,-9961,-332,293), (0,-9844,-703,547),
    (0,-9648,-1113,762),
]


def bound(k, coeff, values, radius, sign=1):
    """Dual upper bound for sign*F_k with oracle pass@K summaries."""
    assert len(coeff) == len(values) in (4, 5)
    a = [Q(v, 10000) for v in coeff]
    display = sum(b*y + abs(b)*radius for b, y in zip(a, values))
    res = sorted((sign*w - a[0]*x - a[1]*y - a[2]*z
                  for w,x,y,z in zip(W[k], W[1], W[16], W[32])), reverse=True)
    # A binary word with c passes maximizes its residual at the c largest
    # coefficients. Its perfect picker reports depend only on c.
    increments = (v - a[3]*W[16][j] - (a[4]*W[32][j] if len(a)==5 else 0)
                  for j,v in enumerate(res))
    return display + 100*max(accumulate(increments, initial=Q(0)))


def check():
    y = list(map(Q, ["41.2","58.8","60.3","75.6"]))
    p32 = (319*Q("84.6") + 79*Q("64.6"))/398
    coarse = [41,59,60,76,81]
    assert all(abs(a-b) <= Q("0.5") for a,b in zip(y+[p32],coarse))
    assert len(UPPER) == len(COARSE) == 32 and len(NEGATIVE) == 7
    for coef,vals,rad in [(UPPER,y,Q(".1")), (COARSE,coarse,Q(".6")),
                          (COARSE,y+[p32],Q(".1"))]:
        tops = [bound(k,c,vals,rad) for k,c in enumerate(coef,1)]
        assert max(tops) < 68-rad
        print("Max VLM upper (%)", float(max(tops)), "at K", tops.index(max(tops))+1,
              "RL minimum (%)", float(68-rad))
    margins = []
    for k,coef in enumerate(NEGATIVE,13):
        low = -bound(k,coef,y,Q(".1"),sign=-1)
        high = Q(k,16)*Q("47.3") + max(0,1-Q(k,16))*Q("75.7")
        margins.append(low-high)
    assert min(margins) > Q(".22")
    print("VLM lower leads over CLIPScore and PickScore (pp)", list(map(float,margins)))

    # Removing P16 and P32 allows a large hidden peak in the relaxed problem.
    counts = [240,69]+[398]*12+[162]+[0]*17
    def f(k):
        return 100*sum(w*c for w,c in zip(W[k],counts))/398
    assert len(counts)==32 and all(abs(f(k)-u)<Q(".1") for k,u in zip((1,16,32),y))
    assert f(5) > 78
    print("Synthetic F1,F16,F32,F5 (%)", [float(f(k)) for k in (1,16,32,5)])

    # Capping full pools under uniform deletion. The last value bounds
    # oracle success in percentage points, including the display radius.
    jetts = [("HumanEval+", Q("67.07"), Q("56.96"), Q("79.89")),
             ("MATH", Q("67.42"), Q("50.09"), Q("80.15"))]
    for name,a,b,oracle in jetts:
        gap = Q(9,10)*(a-b-Q(".02"))-oracle/10
        assert gap > 1
        print(name,"JETTS cap 9 minimum lead (pp)",float(gap))
    print("SWIFT cap 59 minimum lead (pp)",float(Q(59*9-5*100,64)))


if __name__ == "__main__":
    check()
