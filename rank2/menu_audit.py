"""Small, rationally checked synthetic audits. Needs SciPy for LP search only.

Run with python3 -B rank2/menu_audit.py. No external data or files.
The design is for independent draws and a full deployment pool.
"""
from fractions import Fraction as F
from itertools import product
from math import ceil, comb, log, log1p, prod

from scipy.optimize import linprog


def dot(x, y):
    return sum((a * b for a, b in zip(x, y)), F())


def tested(ok, msg):
    if not ok:
        raise ValueError(msg)


def rat(x):
    return F(float(x)).limit_denominator(10**7)


def shares(q):
    q = tuple(F(str(x)) for x in q)
    tested(len(q) >= 2 and min(q) > 0 and sum(q) == 1, "need positive shares summing to 1")
    return q


def design(q, k, tau, *, select_winners=False):
    """Exact primal and dual witnesses after rational reconstruction.

    The returns pi[a,b] are joint row sampling multipliers x[a] * inclusion.
    Sample winner stratum a with probability q[a]*x[a] and then include
    challenger b with probability pi[a,b]/x[a]. Zero x rows are skipped.
    """
    q = shares(q)
    t = len(q)
    tau = F(str(tau))
    tested(0 < tau <= min(1, 2 * (1 - max(q))), "infeasible target")
    tested(2 <= k <= t, "width")
    pairs = [(a, b) for a in range(t) for b in range(t) if a != b]
    # Variables are u, v, x, z, lambda. Maximize tau*lambda - q.(u+v).
    num = 3 * t + len(pairs) + 1
    u, v, x = [range(j*t, (j+1)*t) for j in range(3)]
    z = dict(zip(pairs, range(3*t, num - 1)))

    def vec(coef):
        y = [0.0] * num
        for j, val in coef.items():
            y[j] = float(val)
        return y

    cost = vec({**dict(zip(u, q)), **dict(zip(v, q)), -1: -tau})
    ub = [vec({-1: 1, u[a]: -1, v[b]: -1, z[a, b]: -1}) for a, b in pairs]
    ub += [vec({z[a, b]: 1, x[a]: -1}) for a, b in pairs]
    eq = [vec(dict(zip(x, q)))]
    for a in range(t):
        eq.append(vec({x[a]: 1-k, **{z[a, b]: 1 for b in range(t) if a != b}}))
    bounds = [(0, None)]*(num - 1) + [(None, None)]
    if not select_winners:
        for j in x:
            bounds[j] = (1, 1)
    result = linprog(cost, A_ub=ub, b_ub=[0]*len(ub), A_eq=eq,
                     b_eq=[1]+[0]*t, bounds=bounds, method="highs-ds")
    tested(result.success, result.message)
    val = list(map(rat, result.x))
    U, V, X = [tuple(val[j] for j in block) for block in (u, v, x)]
    P = {ab: val[j] for ab, j in z.items()}
    H = dict(zip(pairs, [rat(-c) for c in result.ineqlin.marginals[:len(pairs)]]))
    lam = val[-1]

    # Exact feasibility of proposed design, LP lower certificate, and attack.
    tested(min(U+V+X) >= 0 and dot(q, X) == 1, "invalid design")
    tested(select_winners or all(r == 1 for r in X), "changed winner frequencies")
    tested(sum(H.values()) == tau and min(H.values()) >= 0, "attack mass")
    for a, b in pairs:
        tested(0 <= P[a,b] <= X[a], "inclusion probability")
        tested(U[a]+V[b]+P[a,b] >= lam, "dual feasibility")
    best_by_row = []
    for a in range(t):
        others = [b for b in range(t) if a != b]
        tested(sum(P[a,b] for b in others) == (k-1)*X[a], "budget")
        tested(sum(H[a,b] for b in others) <= q[a], "row mass")
        tested(sum(H[b,a] for b in others) <= q[a], "column mass")
        best_by_row.append(sum(sorted((H[a,b] for b in others), reverse=True)[:k-1]))
    lower = lam*tau - dot(q,U) - dot(q,V)
    upper = max(r/s for r,s in zip(best_by_row,q)) if select_winners else sum(best_by_row)
    tested(upper == lower == sum(P[ab]*H[ab] for ab in pairs), "duality gap")
    return dict(d=lower, pi=P, x=X, u=U, v=V, lam=lam, H=H)


def draw_count(p, alpha=F(1,20)):
    """Smallest n with (1-p)**n <= alpha. Verify the log estimate exactly."""
    tested(0 < p <= 1 and 0 < alpha < 1, "probability")
    if p == 1:
        return 1
    n = max(1, ceil(log(float(alpha))/log1p(-float(p))))
    while (1-p)**n > alpha:
        n += 1
    while n > 1 and (1-p)**(n-1) <= alpha:
        n -= 1
    return n


def lower_tail(p, n, observed):
    """Exact one-sided binomial p-value for a rational p and small samples."""
    tested(0 <= observed <= n and 0 <= p <= 1, "invalid arguments")
    return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(observed+1))


def fixed_channel(q, menus, *, by_winner=False):
    """Worst absolute identification difference of same-share capacity.

    Channel independently reveals any one listed menu with positive mass.
    LP over the binary displacement witness and exact functional dual.
    Only for tiny examples. Return the verified diameter and a witness.
    """
    q = shares(q)
    r = len(q)
    tested(2 <= r <= 6, "toy size only")
    states = list(product([0,1], repeat=r))
    if by_winner:
        channels = [list(group) for group in menus]
        tested(len(channels)==r and all(any(a in s for s in group)
               for a,group in enumerate(channels)), "missing winner coverage")
        masses = q
    else:
        channels, masses = [list(menus)], [F(1)]
        tested(set(j for s in channels[0] for j in s) == set(range(r)), "missing coverage")
    # X[h,a] is good-world mass assigned to a. Y[h] is bad-world mass.
    cols = [(h,a) for h in states for a in range(r)] + [(h,None) for h in states]
    columns = [(g,h,a) for g in range(len(channels)) for h,a in cols]
    c = [max(h) if a is None else -h[a] for g,h,a in columns]
    eq = [[int(j == a) for g,h,a in columns] for j in range(r)]
    eq += [[int(g==ell and a is not None) for g,h,a in columns]
           for ell in range(len(channels))]
    for ell, channel in enumerate(channels):
        for s in channel:
            for pat in product([0,1], repeat=len(s)):
                eq.append([int(g==ell and tuple(h[j] for j in s)==pat)
                           * (-1 if a is None else 1) for g,h,a in columns])
    rhs = list(q) + list(masses) + [0]*(len(eq)-r-len(masses))
    result = linprog(c, A_eq=eq, b_eq=list(map(float, rhs)), method="highs-ds")
    tested(result.success, result.message)
    vals = list(map(rat, result.x))
    dual = list(map(rat, result.eqlin.marginals))
    tested(min(vals) >= 0 and all(dot(row,vals)==b for row,b in zip(eq,rhs)), "primal")
    tested(all(dot(col,dual) <= g for col,g in zip(zip(*eq), c)), "dual")
    tested(dot(c,vals) == dot(rhs,dual), "duality gap")
    return -dot(c,vals), {j:v for j,v in zip(columns,vals) if v}


def or_gap(t, k):
    """Symmetric case. Minimize width delta with 1-delta <= f(h) <= 1 at h>0.

    The count of observed successes has the hypergeometric sampling law.
    Return the exact gap and coefficients giving f as an observed expectation.
    """
    tested(1 <= k <= t, "width")
    H = [[F(comb(h,j)*comb(t-h,k-j),comb(t,k)) for j in range(k+1)]
         for h in range(t+1)]
    # No orders beyond k. f(0)=0, upper bounds on j>0, lower bounds via delta.
    ub = [row[1:] + [0] for row in H[1:]]
    ub += [[-z for z in row[1:]] + [-1] for row in H[1:]]
    rhs = [1]*t + [-1]*t
    c = [0]*k + [1]
    result = linprog(c, A_ub=[list(map(float,row)) for row in ub],
                     b_ub=rhs, bounds=(None,None), method="highs-ds")
    tested(result.success, result.message)
    vals = list(map(rat, result.x))
    dual = list(map(rat, result.ineqlin.marginals))
    # Reconstruct the alternating signed measure on the binding count levels.
    # This also handles denominators that exceed float-to-rational recovery.
    active = [j for j,z in enumerate(result.ineqlin.marginals) if abs(z)>1e-9]
    levels = [j%t+1 for j in active]
    if len(set(levels))==len(levels)==k+1:
        signed = [F(1,h*prod(h-j for j in levels if j!=h)) for h in levels]
        scale = sum(x for x,j in zip(signed,active) if j>=t)
        dual = [F(0)]*(2*t)
        for x,j in zip(signed,active):
            dual[j] = x/scale if j<t else -x/scale
        gap = dot(rhs,dual)
        # Interpolate f from its active values by p(0)=0 and k active levels.
        # Invert the triangular hypergeometric transform at h=1,...,k.
        values = {0:F(0), **{j%t+1:(F(1) if j<t else 1-gap) for j in active[:-1]}}
        rec = [F(0)]
        for h in range(1,k+1):
            y = sum(v*prod(F(h-j,i-j) for j in values if j!=i)
                    for i,v in values.items())
            rec.append((y-dot(rec,H[h][:h]))/H[h][h])
        vals = rec[1:]+[gap]
    tested(all(dot(row,vals) <= b for row,b in zip(ub,rhs)), "OR primal")
    tested(max(dual)<=0 and all(dot(col,dual)==g for col,g in zip(zip(*ub),c)), "OR dual")
    tested(vals[-1] == dot(rhs, dual), "OR gap")
    return vals[-1], [F(0)] + vals[:-1]


def pair_rule(q, tau):
    """Return the best worst-case detection probability and its two prefixes.

    The two prefix lengths index winners then challengers in descending q.
    A draw chooses distinct a,b in these prefixes with mass proportional to q[a].
    """
    q = sorted(shares(q), reverse=True)
    r, tau = len(q), F(str(tau))
    tested(0 < tau <= min(1,2*(1-q[0])), "infeasible threshold")
    cum = F()
    opts = []
    for b, weight in enumerate(q, start=1):
        cum += weight
        opts.append(((tau-1+cum)/(b-cum),r,b))
        if b > 1:
            opts.append(((tau-2+2*cum)/((b-1)*cum),b,b))
    return max(opts)


def priced_detection(q, tau, z, prices):
    """Minimum violation probability at one price vector and one challenger.

    z[a,b] is the stratum multiplier times the challenger probability.
    Reconstruct a dual bound and a matching adversary with rational arithmetic.
    """
    q, tau = shares(q), F(str(tau))
    p = tuple(F(str(x)) for x in prices)
    systems = range(len(q))
    tested(len(p) == len(q) and max(p)-min(p)<=1, "price span")
    tested(0 < tau <= min(1,2*(1-max(q))), "threshold")
    tested(all(z[a,b]>=0 for a in systems for b in systems if b!=a), "sampling")
    tested(sum(q[a]*z[a,b] for a in systems for b in systems if b!=a)==1, "sampling mass")
    cols, costs = [], []
    for a in systems:
        for b in systems:
            if a==b:
                cols.append((a,b,F(0)))
                costs.append(F(0))
                continue
            cuts = {s:p[s]-p[a]+int(s!=b) for s in systems if s!=a}
            gains = {F(-1),F(1)} | {v for v in cuts.values() if -1<=v<=1}
            for gain in sorted(gains):
                cols.append((a,b,gain))
                cost = sum(z[a,s] for s in cuts if gain>cuts[s])
                grades = [F(0)] * len(q)
                grades[a] = 1-max(gain,0)
                grades[b] = 1-max(-gain,0)
                checked = sum(z[a,s] for s in cuts if grades[s]-p[s]>grades[a]-p[a])
                tested(cost==checked and grades[b]-grades[a]==gain, "grade witness")
                costs.append(cost)
    eq = [[int(s==col[j]) for col in cols] for j in [0,1] for s in systems]
    mult = [-t for a,b,t in cols]
    rhs = q + q
    result = linprog(list(map(float,costs)), A_ub=[list(map(float,mult))],
                     b_ub=[-float(tau)], A_eq=eq, b_eq=list(map(float,rhs)), method="highs-ds")
    tested(result.success, result.message)
    y = list(map(rat,result.x))
    u = list(map(rat,result.eqlin.marginals))
    v = rat(result.ineqlin.marginals[0])
    tested(min(y)>=0 and dot(mult,y)<=-tau and all(dot(row,y)==g for row,g in zip(eq,rhs)),
           "price primal")
    tested(v<=0 and all(dot(col,u)+m*v<=c for col,m,c in zip(zip(*eq),mult,costs)),
           "price dual")
    tested(dot(y,costs)==dot(rhs,u)-v*tau, "price gap")
    return dot(y,costs)


def run_checks():
    from itertools import combinations

    # The compact design LP also returns a feasible worst-case attack.
    q = [F(w,100) for w in (50,45,3,1,1)]
    tau = F(1,5)
    for selectable in [False,True]:
        plan = design(q,2,tau,select_winners=selectable)
        tested(priced_detection(q,tau,plan["pi"],[0]*5)==plan["d"], "price reduction")
    z = {(0,1): F(1), (1,0): F(1)}
    for p in [(0,1),(1,0)]:
        d = priced_detection([F(1,2)]*2,1,z,p)
        tested(d==F(1,2) and lower_tail(d,5,0)==F(1,32), "fixed price test")
    fail = sum(len(set(a))==1 for a in product([0,1],repeat=5))
    tested(fail==2 and F(fail,32)>F(1,20), "post-fit failure")
    cases = [("uniform pair",tau/10,2), ("winner + uniform",tau/4,2),
             ("winner + optimized",design(q,2,tau)["d"],2),
             ("optimized strata",design(q,2,tau,select_winners=True)["d"],2),
             ("all grades",tau,5)]
    tested([p for _,p,_ in cases]==[F(1,50),F(1,20),F(1,8),F(1,7),tau], "example")
    print("Zero-event comparisons at alpha=0.05")
    for label,p,k in cases:
        n = draw_count(p)
        tested(lower_tail(p,n,0) <= F(1,20) < lower_tail(p,n-1,0), "sample count")
        print(label, "p =", p, "prompt draws =", n, "grade cap =", n*k)
    for w in [(1,1),(8,1,1),(47,31,12,10),(19,19,7,3,2),(7,6,4,3,1,1)]:
        weights = [F(x,sum(w)) for x in w]
        for tau in [F(1,20),min(1,2*(1-max(weights)))]:
            direct,_,_ = pair_rule(weights,tau)
            tested(direct==design(weights,2,tau,select_winners=True)["d"], "prefix formula")
    for k in [2,3,4,5]:
        tested(design([F(1,5)]*5,k,F(1,4))["d"]==F(k-1,16), "uniform symmetry")

    for r in range(2,5):
        for k in range(1,r+1):
            menus = list(combinations(range(r),k))
            gap,_ = fixed_channel([F(1,r)]*r,menus)
            tested(gap==or_gap(r,k)[0], "channel vs polynomial LP")
            if k>=2:
                by_a = [[s for s in menus if a in s] for a in range(r)]
                gap,_ = fixed_channel([F(1,r)]*r,by_a,by_winner=True)
                tested(gap==or_gap(r-1,k-1)[0], "anchored vs OR")
    for q in [(F(2,3),F(1,3)),(F(1,2),F(1,3),F(1,6))]:
        gap,_ = fixed_channel(q,[(i,) for i in range(len(q))])
        tested(gap == 1-max(q), "single-label channel")

    print("Uniform-share identification diameter")
    for t in (8,16,32):
        print(t, "active systems", [str(or_gap(t,k)[0]) for k in (2,4,6,8)])
    print("PASS: exact rational checks of LP witnesses, prefix rules and audit costs")


if __name__ == "__main__":
    run_checks()
