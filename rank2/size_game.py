"""Exact size-matched quartet regret witnesses. No archives, random draws or LP.

python -B -m rank2.size_game
The two-judge count law is algebraic. Three- and four-judge count tables were discovered
on synthetic classes by LP and are checked here with exact fractions.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import comb


def band_pair(t):
    """Classes common, A-only, B-only, outside. Return sizes and count law.

    Conditional on a count vector, sample uniformly without replacement inside
    each class, independently between classes. A is the favored judge.
    """
    u = F(t-1,3)
    s = (t-1)//3+1
    a = (t+10)//9  # ceil((t+2)/9)
    b = s-a
    r = t-a-2*b
    e = u-(s-1)
    D = F(t*(t-1),12)
    P = D-s*e-comb(s,2)
    y = b*(1-e)
    w = b*(u-b)/2
    z = (b*(u-1)/2-P)/2
    h = (b*(b-1)-6*z-w)/2
    scaled = {
        "0103": P-z, "0301": z, "0112": b*e, "0121": comb(b,2),
        "1003": a*e, "1012": a*b-y+h, "1111": y-2*h, "1210": h,
        "2002": comb(a,2)-w/2, "2200": w/2,
    }
    if a<2 or min(b,r)<3 or min(scaled.values())<0:
        raise ValueError("this count formula is infeasible for the requested size")
    return (a,b,b,r),{tuple(map(int,k)):v/D for k,v in scaled.items() if v}


def verify_pairs(sizes,law):
    """Dividing the factorial moments by class sizes gives named pair exposures."""
    t = sum(sizes)
    assert min(sizes)>0 and sum(law.values())==1 and min(law.values())>0
    assert all(len(c)==len(sizes) and sum(c)==4 and all(0<=n<=size for n,size in zip(c,sizes))
               for c in law)
    for j,g in enumerate(sizes):
        assert sum(w*c[j] for c,w in law.items())==F(4*g,t)
    for j,l in combinations_with_replacement(range(len(sizes)),2):
        z = sum(w*c[j]*(c[l]-int(j==l)) for c,w in law.items())
        assert z==F(12*sizes[j]*(sizes[l]-int(j==l)),t*(t-1))


def diameter(t):
    m = (t+1)//3
    return 1-F(4*m,t)+F(12*comb(m,2),t*(t-1))


def check_swap(t):
    sizes,law = band_pair(t)
    schedules = [law,{(c,b,a,r):w for (c,a,b,r),w in law.items()}]
    # Common first, then preferred band, then outside, then other band.
    # Reverse judge names and complement all grades for question 2.
    orders = [(0,1,3,2),(0,2,3,1)]
    assert sizes[1]==sizes[2]
    for i,d in enumerate(schedules):
        verify_pairs(sizes,d)
        for j in range(2):
            def success(order):
                return sum(w for c,w in d.items() if next(g for g in order if c[g])!=3)
            v1 = success(orders[j])
            v2 = 1-success(orders[1-j])
            assert v1==(1 if i==j else 1-diameter(t))
            assert v2==(diameter(t) if i==j else 0)
            assert (v1+v2)/2==(1+(1 if i==j else -1)*diameter(t))/2
    return diameter(t)/2


# At t=20 the three bands share a core. Each low band hits 0, 1, or 2
# systems. Favor band 0. The two nonfavored bands are exchangeable.
ROWS20 = {
    "22000":81, "20002":63, "13000":48, "11110":108, "10111":468,
    "03001":13, "02110":16, "02011":8, "01120":88, "01021":488, "01003":139,
}
# At t=31 three bands have additional pairwise overlaps. Band 0 has the
# smaller chance of being hit. Give grade 1 only to systems outside all bands.
ROWS31 = {
    "20020000":5, "20000200":13, "11010100":10, "11010010":6,
    "11000200":29, "11000002":27, "10001200":9, "10001002":63,
    "02020000":1, "02010100":11, "01100002":24, "01011100":6,
    "01001011":90, "00012100":9, "00012001":12, "00010201":21,
    "00010102":12, "00010003":21, "00002110":15, "00000112":81,
}


def three(t):
    """Return class sizes, band memberships and all three exact count laws."""
    if t==20:
        sizes = (3,4,4,4,5)
        classes = ("012","0","1","2","")
        rows = ROWS20
    elif t==31:
        sizes = (3,2,2,2,4,4,4,10)
        classes = ("012","01","02","12","0","1","2","")
        rows = ROWS31
    else:
        raise ValueError("three-judge tables cover only 20 and 31")
    def apply(key,permutation):
        return "".join(sorted(permutation[int(j)] for j in key))
    schedules = []
    for perm in ("012","120","201"):
        d = Counter()
        for swap in ("012","021"):
            renaming = "".join(perm[int(j)] for j in swap)
            ids = [classes.index(apply(key,renaming)) for key in classes]
            assert tuple(sizes[i] for i in ids)==sizes
            for c,w in rows.items():
                v = [0]*len(ids)
                for i,n in zip(ids,c):
                    v[i] = int(n)
                d[tuple(v)] += F(w,2*sum(rows.values()))
        schedules.append(d)
    return sizes,classes,schedules



# One good system for each nonempty proper subset of four judges, then
# six failures. Each judge ranks the seven systems containing it first.
# Symmetrize counts under all permutations fixing the favored judge.
ROWS4 = {
    "0111000100000000":810,   "0110100000000001":8,    "0110000100000001":3815,
    "0110000011000000":1027,  "0110000000110000":660,  "0110000000100010":250,
    "0100101000010000":782,   "0100101000000010":1288, "0100100000010010":1299,
    "0100100000000101":12061, "0100100000000002":934,  "0100001000100001":6120,
    "0100000101010000":3844,  "0100000101000010":1232, "0100000001100001":250,
    "0100000000011001":945,   "0100000000001002":7245, "0100000000000003":1920,
    "0000110001000001":5308,  "0000110000010100":812,  "0000100100000002":8190,
    "0000100011000001":2087,  "0000100010010010":502,  "0000100010000110":1088,
    "0000100000110010":2070,  "0000100000011010":1131, "0000000100100011":5870,
    "0000000100100002":2070,  "0000000100001101":5971, "0000000100001002":1616,
    "0000000000011002":300,   "0000000000010003":4945,
}


# Same membership classes at t=31. Each judge has two private successes
# at ranks 1 and 2. Every system in a double or triple class fails.
ROWS4_31 = {
    "0200110000000000":880,  "0200001000000001":212,  "0200000000101000":756,
    "0110110000000000":1224, "0110000000100001":580,  "0110000000000011":5588,
    "0100110100000000":1536, "0100100010001000":4520, "0100001000011000":24,
    "0100001000010001":5720, "0100000100101000":1024, "0100000100001010":312,
    "0100000001000002":3696, "0100000000010110":1648, "0000210000001000":217,
    "0000210000000010":97,   "0000200110000000":668,  "0000200000101000":866,
    "0000110000100001":96,   "0000110000002000":864,  "0000110000001001":2164,
    "0000100100110000":824,  "0000100000100002":948,  "0000100000020010":412,
    "0000100000000012":6762, "0000000110001100":512,  "0000000110000002":668,
    "0000000100010011":2872, "0000000000121000":188,  "0000000000120001":16,
    "0000000000101002":862,  "0000000000002110":984,
}


def four(t):
    from itertools import permutations
    if t==20:
        sizes = (1,)*14+(6,)
        rows = ROWS4
    elif t==31:
        sizes = (2,)*6+(1,)*4+(2,)*4+(7,)
        rows = ROWS4_31
    else:
        raise ValueError("four-judge tables cover only 20 and 31")
    classes = ("01","02","03","12","13","23","012","013","023","123","0","1","2","3","")
    designs = [Counter() for _ in range(4)]
    for p in permutations("0123"):
        ids = [classes.index("".join(sorted(p[int(j)] for j in key))) for key in classes]
        assert tuple(sizes[i] for i in ids)==sizes
        for word,value in rows.items():
            assert len(word)==16 and word[0]=="0"  # empty four-way intersection
            new = [0]*15
            for i,digit in zip(ids,word[1:]):
                new[i] = int(digit)
            designs[int(p[0])][tuple(new)] += F(value,6*sum(rows.values()))
    return sizes,classes,designs


def check_multi(t,J):
    assert J in (3,4)
    sizes,classes,schedules = three(t) if J==3 else four(t)
    assert sum(sizes)==t and len(schedules)==J
    private = (J,t)==(4,31)
    band_size = (t-1)//3+1
    if private:
        base = F(8,t)-F(12,t*(t-1))
        good = [len(key)<=1 for key in classes]
    else:
        base = 1-diameter(t) if t==20 else 0
        good = [bool(key)==(t==20) for key in classes]
    grade_words = set()
    for i,d in enumerate(schedules):
        verify_pairs(sizes,d)
        for j in range(J):
            band = [str(j) in key for key in classes]
            assert sum(b*n for b,n in zip(band,sizes))==band_size
            def priority(r):
                if private:
                    if classes[r]==str(j):
                        return 0
                    return 1 if band[r] else 2 if good[r] else 3
                return 0 if band[r] else 1 if not classes[r] else 2
            order = sorted(range(len(sizes)),key=priority)
            grade_words.add(tuple(int(good[r]) for r in order for _ in range(sizes[r])))
            hits = [sum(n for b,n in zip(band,c) if b) for c in d]
            if (i==j)==(t==20):
                assert min(hits)>=1
            else:
                assert max(hits)<=2
            utility = sum(w for c,w in d.items() if good[next(r for r in order if c[r])])
            assert utility==base+int(i==j)*diameter(t)
    assert len(grade_words)==1
    return (J-1)*diameter(t)/J


if __name__=="__main__":
    for t in (13,16,17,18,19,20,21,22,23,25,26,28,29,31,32,34,37,40):
        print("PASS two",t,check_swap(t))
    for t,J in ((20,3),(31,3),(20,4),(31,4)):
        print("PASS multi",t,J,check_multi(t,J))
