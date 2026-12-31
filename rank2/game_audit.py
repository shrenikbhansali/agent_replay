"""Independent exact audit of pair-exposure regret. No archive inputs or optimizers.

Call certify(U, record) on the same menu-by-judge matrix and solve() result
used by gap_game. Inputs are the exact rationals represented by their numbers.
The repaired schedules are for certification only. No change to the fitted
decisions or their assessment is applied. See game_audit.md.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, lcm, nextafter, inf
from hashlib import sha256


def integers(values):
    """Encode the exact represented numbers as integers at a common scale."""
    ratios = [v.as_integer_ratio() if hasattr(v,"as_integer_ratio")
              else float(v).as_integer_ratio() for v in values]
    den = lcm(*(d for n,d in ratios))
    return [n*(den//d) for n,d in ratios], den


def probabilities(values):
    x,d = integers(values)
    assert min(x)>=0 and abs(sum(x)-d)*10**8 < d
    return x,d


def edges(t,k):
    pairs = list(combinations(range(t),2))
    indices = {p:i for i,p in enumerate(pairs)}
    return pairs,[tuple(indices[p] for p in combinations(s,2)) for s in combinations(range(t),k)]


def residual(w, faces, count):
    """Numerator of target minus observed pair frequencies. Denominator count*sum(w)."""
    load = [0]*count
    for value,ids in zip(w,faces):
        if value:
            for p in ids:
                load[p] += value
    num = len(faces[0])*sum(w)
    return [num-count*x for x in load]


def repair(t,k,pairs,faces,w):
    """Exact integer pair-balance repair. Result normalized by its own sum."""
    assert len(w)==len(faces) and min(w)>=0 and sum(w)>0
    r = residual(w,faces,len(pairs))
    if not any(r):
        return w
    if k==2 or t-k<2:
        corrected = [1]*len(w)
    else:
        a,b = comb(t-4,k-2),comb(t-4,k-3)
        c = a+(t-2)*b
        stars = [0]*t
        for value,(i,j) in zip(r,pairs):
            stars[i] += value
            stars[j] += value
        x = [c*value-b*(stars[i]+stars[j]) for value,(i,j) in zip(r,pairs)]
        z = [weight*len(pairs)*a*c + sum(x[p] for p in f) for weight,f in zip(w,faces)]
        shift = max(0,-min(z))
        corrected = [v+shift for v in z]
    assert min(corrected)>=0 and sum(corrected)>0
    assert not any(residual(corrected,faces,len(pairs)))
    return corrected


def sparse(row,m):
    if row["w"]=="uniform":
        assert row["support"]==m
        return [1]*m,m
    w = [0]*m
    assert row["support"]==len(row["w"])
    for i,v in row["w"]:
        assert 0<=i<m and w[i]==0 and v>0
        w[i] = v
    return probabilities(w)


def outward(x,upper):
    z = float(x)
    if (F(z)<x if upper else F(z)>x):
        z = nextafter(z,inf if upper else -inf)
    return z


def certify(U,record):
    """Rigorous game bounds for *represented U*. All returned floats round outward.

    The L1 distance also bounds any change in a held-out witness contrast
    with payoff differences in [-1,1], before numerical evaluation error.
    A and U both use lexicographic menu rows. No optimizer or rank2 imports.
    """
    if not __debug__:
        raise RuntimeError("verification needs enabled assertions")
    t,k = record["t"], record["k"]
    assert 2<=k<=t
    if "U" in record:
        assert sha256(U.tobytes()).hexdigest()==record["U"]
    pairs,faces = edges(t,k)
    m,J = len(faces),len(record["pi"])
    assert len(U)==m and all(len(row)==J for row in U)
    u,D = integers(v for row in U for v in row)
    assert min(u)*10**8>=-D and (max(u)-D)*10**8<=D
    utility = [u[i:i+J] for i in range(0,len(u),J)]
    pi,_ = probabilities(record["pi"])
    P = sum(pi)
    rows = record["rows"]
    mass,L = probabilities(r["mass"] for r in rows)
    M = sum(mass)
    lower = [F(0)]*J
    distance = F(0)
    defect = F(0)
    for z,r in zip(mass,rows):
        j = r["j"]
        assert 0<=j<J
        w,W = sparse(r,m)
        a = sum(w)
        before = residual(w,faces,len(pairs))
        defect = max(defect,F(max(map(abs,before)),a*len(pairs)))
        q = repair(t,k,pairs,faces,w)
        Q = sum(q)
        distance += F(z*sum(abs(L*W*v-M*Q*x) for v,x in zip(q,w)),M*Q*L*W)
        value = [sum(v*r0[i] for v,r0 in zip(q,utility)) for i in range(J)]
        for i in range(J):
            lower[i] += F(z*(value[j]-value[i]),M*Q*D)
    # An arbitrary dual vector becomes a valid upper bound by adding
    # its largest positive pointwise violation to its objective.
    assert J==len(record["dual"])
    mixed = [sum(v*x for v,x in zip(row,pi)) for row in utility]
    majorants = []
    for j,trial in enumerate(record["dual"]):
        dual,B = integers(trial)
        assert len(dual)==len(pairs)
        excess = max(B*(P*row[j]-mix)-P*D*sum(dual[p] for p in f)
                     for row,mix,f in zip(utility,mixed,faces))
        upper = F(len(faces[0])*sum(dual),B*len(pairs)) + F(max(excess,0),B*P*D)
        majorants.append(upper)
    lo,hi = max(F(0),min(lower)),max(majorants)
    assert hi>=lo
    return dict(lower=outward(lo,False), upper=outward(hi,True),
                gap=outward(hi-lo,True), lower_exact=str(lo), upper_exact=str(hi),
                input_pair_residual=outward(defect,True),
                joint_l1_bound=outward(distance,True))


def test_exact():
    # Three disjoint pairs. Every triple either chooses one endpoint of each,
    # or contains exactly one complete pair. The former have fixed mass 2/5.
    t,k = 6,3
    def parity(s):
        return (-1)**sum(s) if len({v//2 for v in s})==3 else 0
    v = [parity(s) for s in combinations(range(t),k)]
    U = [[F(1+x,2),F(1-x,2)] for x in v]
    dual = [F(1,6)-F(i//2==j//2,2) for i,j in combinations(range(t),2)]
    rows = []
    for j,sgn in enumerate([1,-1]):
        w = [[i,F(1+sgn*x,20)] for i,x in enumerate(v) if 1+sgn*x]
        rows.append(dict(w=w,j=j,mass=.5,support=len(w)))
    rec = dict(t=t,k=k,pi=[.5,.5],rows=rows,dual=[dual,dual])
    r = certify(U,rec)
    assert r["lower_exact"]==r["upper_exact"]=="1/5" and r["joint_l1_bound"]==0
    for i,sign in enumerate([1,-1]):
        rows[0]["w"][i][1] += F(sign,10**10)
    rows[1]["mass"] += 1.e-11
    rec.update(pi=[.5,.5+1.e-11],dual=[[float(d) for d in dual]]*2)
    a = certify(U,rec)
    assert F(a["lower_exact"])<=F(1,5)<=F(a["upper_exact"])
    assert 0<a["joint_l1_bound"]<1.e-7 and 0<a["input_pair_residual"]<1.e-8
    for t,k in [(6,2),(8,4),(7,5),(5,4),(4,4),(16,4)]:
        p,f = edges(t,k)
        repair(t,k,p,f,[(i*i+1)%11 for i in range(len(f))])


# Independent example checks. Generate each line as a two-point affine span.
def mul(a,b):
    x = (a if b&1 else 0)^((a<<1) if b&2 else 0)
    return x^7 if x&4 else x


def scale(a,b):
    return mul(a,b%4)+4*mul(a,b//4)


def lines(layout):
    rows = tuple(int(s,16) for s in layout)
    assert sorted(rows)==list(range(16))
    blocks = {frozenset(rows[a^scale(r,a^b)] for r in range(4))
              for a,b in combinations(range(16),2)}
    assert len(blocks)==20 and all(len(s)==4 for s in blocks)
    assert all(sum({a,b}<=s for s in blocks)==1 for a,b in combinations(range(16),2))
    assert all(sum(not s&t for t in blocks)==3 for s in blocks)
    return blocks


def test_family():
    for family in (("01234576b89a","01482596b37a","024a1597b368","067912b4a385"),
                   ("01234a68795b","267a04b89135","02451a68937b","124708b6a359",
                    "036714ba9285","04691b57823a","236b04a87195")):
        designs = [lines(s+"cdef") for s in family]
        pair_records = []
        for j,name in enumerate(family):
            good = [tuple(int(x,16) for x in name[h:h+4]) for h in (0,4,8)]
            records = Counter()
            cases = product(range(3),range(4),[1,-1]) if len(family)==4 else [(0,0,1)]
            for start,offset,step in cases:
                def row(k):
                    s = good[(start+k)%3] if k>=0 else tuple(range(12,16))
                    return s[offset:]+s[:offset]
                order = row(0)[::step]+row(-1)[::step]+(row(1)+row(2))[::step]
                for r,i in enumerate(order):
                    records[i,r] += 1
                    for z in order[r+1:]:
                        records["pair",i,z] += 1
                for i,d in enumerate(designs):
                    assert sum(any(a<12 for a in block) for block in d)==19
                    assert sum(next(a for a in order if a in block)<12 for block in d)==(19 if i==j else 14)
            pair_records.append(records)
        if len(family)==4:
            assert all(z==pair_records[0] for z in pair_records)


def test_reversal():
    sigma = (0,1,4,5,2,3,6,7,9,8,13,12,11,10,15,14)
    D,E = lines("0123456789abcdef"),lines("0145236798dcbafe")
    assert E=={frozenset(sigma[x] for x in b) for b in D}
    order = tuple(int(s,16) for s in "01297b3ed4cf85a6")
    good = {1,2,3,4,5,7,14,15}
    easy = {0,1,2,3,4,5,8,14}
    assert all(g&easy for g in D|E)
    reported = [[13,8,8,13],[9,4,4,9],[12,7,7,12],[16,11,11,16]]
    hist = Counter()
    for i,(flip,step) in enumerate(product([0,1],[1,-1])):
        grades = [int((x in good)^flip) for x in range(16)]
        a = order[::step]
        judges = (a,tuple(sigma[x] for x in a))[::1-2*flip]
        for shift in range(16):
            totals = []
            for j,r in enumerate(judges):
                for k,d in enumerate([D,E]):
                    wins = [next(x for x in r if x^shift in g) for g in d]
                    totals.append(sum(grades[x] for x in wins))
                    hist.update((j,k,x^shift) for x in wins)
            assert totals==reported[i]
    assert len(hist)==64 and set(hist.values())=={80}
    assert (F(1,2)+1-F(comb(8,4),comb(16,4)))/2==F(19,26)


def test_bands():
    for t,k in [(20,4),(31,4),(16,4),(16,3),(12,4),(9,3),(17,5)]:
        s = (t+k-3)//(k-1)
        if s<k and (s-1)*k<t-1:
            assert (t-1)%(k-1)==0
            s += 1
        m = min(s,k)
        mu = F(s*k,t)
        nu = F(s*(s-1)*k*(k-1),t*(t-1))
        gap = 1-mu+nu/2
        x = 2*gap/((m-1)*(m-2))
        y = mu-1-(m-1)*x
        for law in [{0:gap,1:mu-nu,2:nu/2},{1:1-x-y,2:y,m:x}]:
            assert min(law.values())>=0 and sum(law.values())==1
            assert sum(i*p for i,p in law.items())==mu
            assert sum(i*(i-1)*p for i,p in law.items())==nu


if __name__=="__main__":
    test_exact()
    test_family()
    test_reversal()
    test_bands()
    print("PASS synthetic exposure and exact game checks")
