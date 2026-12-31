"""Independent numerical replay of the promoted seven-task nested-menu study.

Only the authenticated data readers and split provenance are shared. The input
pins bind this to the assessed run. Use the same Intel CPU family for the
registered floating-point history order. Alternative tie handling is reported
separately, without changing any comparison to the published values.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT/"rank2/evidence"
PINS = {
    "prereg/rank2_identity_aux.json":"2f26433a882fe39fb499d2af2183fbca77da9269032c3162979a16b081fe983e",
    "prereg/rank2_expansion_forecast.json":"64ce068d9edb2bee0ccd8256afb82d6919129b8da92f6376267c9a0e673e096a",
    "rank2/evidence/expansion_assessment.json":"dc2fc88499e2a5737393cb1270389c2c9abf67cf191e94d401429242655f2444",
}
FIVE = ("bbh","korbench","finqa","medqa","kandk")
THREE = ("bbh","medqa","kandk")
TASKS = FIVE + ("humaneval","mbpp")
DRAWS = 16384
SEED = 2026123161
ACTIONS = ("H","S","A")
GAPS = ("S-A","S-H")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def token(a, dtype="<i4"):
    return sha256(np.asarray(a,dtype=dtype).tobytes(order="C")).hexdigest()


def read_locks():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    results = []
    for name,pin in PINS.items():
        body = (ROOT/name).read_bytes()
        assert sha256(body).hexdigest() == pin, name
        results.append(json.loads(body))
    aux,f,obs = results
    assert aux["sealed"] is f["sealed"] is True
    assert f["pins"] == obs["inputs"]["pins"]
    assert obs["inputs"]["job"] == f["job"] and obs["scope"] == "assessment"
    assert obs["inputs"]["lock"] == PINS["prereg/rank2_expansion_forecast.json"]
    assert obs["script"] == f["pins"]["rank2/expansion_assess.py"]
    assert all(sha(ROOT/k) == h for k,h in f["pins"].items())
    assert set(f["forecast"]) == set(obs["panels"]) == set(TASKS)
    assert set(obs["summary"]) == {"five","three"} and f["gaps"] == list(GAPS)
    assert aux["meta"]["seed"] == obs["seed"] == SEED
    assert aux["meta"]["draws"] == obs["draws"] == DRAWS
    return aux,f,obs


def load(aux):
    """Use verified input matrices only. Avoid the scientific evaluation path."""
    from rank2.identity_aux import metadata
    from rank2.identity_verify import proof
    from rank2.identity_rbench import data, enrollment
    from rank2.rbench_bank import cohort

    assert aux["meta"] == metadata()
    manifest = proof()
    path = ROOT/".bench/rank2"/manifest["job"]/"components.json"
    assert sha(path) == manifest["groups"]
    before, primary = json.loads(path.read_bytes())
    assert primary == sorted(set(primary))
    bank,screen = enrollment()
    spec = json.loads((EVID/"rbench_aux.json").read_bytes())
    assert set(spec["tasks"]) == set(spec["evidence"]) == set(TASKS)
    assert spec["code"] == sha(ROOT/"rank2/identity_rbench.py")
    assert spec["enrollment"] == sha(EVID/"rbench_enroll.json")
    systems = cohort()
    assert systems == sorted(set(systems)) and len(systems) == 20
    train, test = set(before), set(primary)
    tables = {}
    for name in TASKS:
        # Keep the advanced indexing operation even when it is the identity.
        raw = data(name,bank,spec["evidence"],True)
        lock = aux["panels"]["rbench/"+name]
        assert lock["systems"] == systems == bank["suites"][name]["common"]
        panels = []
        for d,side,phase in zip(raw,("select","assess"),("history","future")):
            assert d.systems == systems and d.judges == lock["judges"] == ["l1","q17","q4","tulu"]
            assert np.isin(d.y,[0.,1.]).all() and d.name == "rbench/"+name
            j = [d.systems.index(k) for k in systems]
            part = replace(d,scores=d.scores[:,j,:],y=d.y[:,j])
            desc = part.desc()
            if phase=="future":
                desc["labels"] = None
            assert desc == lock[phase]
            assert all(desc[k] == screen["panels"][name][side][k] for k in ("n","groups"))
            panels.append(part)
        a,b = tables[name] = tuple(panels)
        train.update(a.groups)
        test.update(b.groups)
        print("verified inputs",name,flush=True)
    assert train.isdisjoint(test)
    assert sum(x.startswith("rbench:") for x in train|test) == screen["groups"]
    return tables,primary


class Checks:
    """Exact categorical commitments and absolute errors for numerical fields."""
    def __init__(self):
        self.counts = Counter()
        self.errors = defaultdict(float)
        self.digest = sha256()

    def check(self, category, actual, expected, path=""):
        if isinstance(expected,dict):
            assert set(actual)==set(expected), (category,path,set(actual)^set(expected))
            for k,v in expected.items():
                self.check(category,actual[k],v,path+"/"+k)
        elif isinstance(expected,list):
            assert len(actual)==len(expected), (category,path)
            for i,(x,y) in enumerate(zip(actual,expected)):
                self.check(category,x,y,path+"/"+str(i))
        else:
            self.counts[category] += 1
            if type(expected) is float:
                v = float(actual)
                err = abs(v-expected)
                assert err < 1.e-8, (category,path,err,v,expected)
                self.errors[category] = max(self.errors[category],err)
            else:
                assert actual == expected, (category,path,actual,expected)
                v = expected
            self.digest.update(json.dumps([category,path,v],allow_nan=False).encode()+b"\n")


def weights(g):
    count = Counter(g)
    sizes = np.array([count[h] for h in g])
    mass = 1./sizes
    return mass/mass.sum(), math.lcm(*set(count.values()))//sizes


def priority(values):
    """Only H uses 1e-12 tolerance. Remaining scores descend with stable ties."""
    first = next(i for i,v in enumerate(values) if v >= max(values)-1.e-12)
    rest = sorted((i for i in range(len(values)) if i!=first),key=lambda i:-values[i])
    return np.array([first,*rest])


def tied_priority(values):
    """Numerical sensitivity only, applying the tolerance on every removal."""
    todo = set(range(len(values)))
    out = []
    while todo:
        largest = max(values[i] for i in todo)
        i = min(i for i in todo if values[i] >= largest-1.e-12)
        todo.remove(i)
        out.append(i)
    return np.array(out)


def calibration(metric, labels, mass):
    """Search exact tie thresholds with integer correct and tied pair counts."""
    i,j = np.tril_indices(metric.shape[1],-1)
    dx = metric[:,i]-metric[:,j]
    dy = labels[:,i]-labels[:,j]
    ww = np.broadcast_to(mass[:,None],dx.shape)
    # A positive optimum threshold is first attained when a label tie
    # becomes a predicted tie. Strict-correct pairs leave the total there.
    def distribution(mask):
        d = np.abs(dx[mask])
        p = np.argsort(d)
        return d[p],np.r_[0,np.cumsum(ww[mask][p])]
    a, tied = distribution(dy==0)
    b, correct = distribution((dx*dy)>0)
    cutoff = np.unique(np.r_[0.,a])
    hits = tied[np.searchsorted(a,cutoff,"right")] + correct[-1] - correct[np.searchsorted(b,cutoff,"right")]
    total = len(i)*int(mass.sum())
    optimum = int(hits.max())
    eps = cutoff[np.flatnonzero(optimum-hits <= total*1.e-12)[0]]
    return optimum/total,float(eps)


def fit(x,y,groups):
    w,mass = weights(groups)
    rates = w@y
    order = priority(rates)
    # Check that the near-tie sensitivity gives the exact integer ranking.
    hist = mass@y.astype(np.int64)
    alt = tied_priority(rates)
    assert alt.tolist() == sorted(range(len(rates)),key=lambda j:-int(hist[j]))
    pair,threshold = zip(*(calibration(r,y,mass) for r in x.transpose(2,0,1)))
    p = priority(pair)[0]
    return w,rates,order,alt,int(p),pair,threshold


def winners(order,x):
    """Recompute the maximum on each prefix with no shared incumbent state."""
    return np.column_stack([order[np.argmax(x[:,order[:k]],axis=1)]
                            for k in range(1,len(order)+1)])


def selected(y,u):
    return y[np.arange(len(y))[:,None],u]


def voting(x):
    hit = x == x.max(1)[:,None]
    return hit/hit.sum(1)[:,None]


def offsets(x,y,z,w):
    def residual(a):
        centered = a-a.mean(1)[:,None]
        return centered-w@centered
    u,v = residual(x),residual(y)
    spread = w@(u*u).mean(1)
    slope = max(0.,(w@(u*v).mean(1))/spread) if spread > 1.e-24 else 0.
    intercept = w@y-slope*(w@x)
    return intercept+slope*z,slope,float(slope*math.sqrt(spread))


def rules(x,y,z,w,p,lock,check):
    full = [w@np.sum(voting(r)*y,axis=1) for r in x.transpose(2,0,1)]
    f = int(priority(full)[0])
    check.check("historical",full,lock["training"]["Full"])
    assert f == lock["choices"]["Full"]
    shifted,slope,scale = offsets(x[:,:,p],y,z[:,:,p],w)
    check.check("historical",slope,lock["slopes"][p])
    # Rank-percentile is the mean of wins plus half of tied opponents.
    t = z.shape[1]
    signs = np.sign(z[:,:,None,:]-z[:,None,:,:]).sum(2)
    borda = ((signs+t-1)/(2*(t-1))).mean(2)
    fields = dict(Pair=z[:,:,p],Full=z[:,:,f],PairOffset=shifted,Borda=borda)
    fields.update({"Raw"+str(j):r for j,r in enumerate(z.transpose(2,0,1))})
    for key,raw in fields.items():
        # Dense descending class 1 is the top tied score.
        ranks = np.array([len(np.unique(row))-np.unique(row,return_inverse=True)[1] for row in raw])
        check.check("order_hash",token(ranks,"u1"),lock["orders"][key],key)
    return fields,scale


def profile(order, x, y, w, action, oracle):
    """Audit all 20 prefix choices, the attainable curve and realized switches."""
    z = selected(y,action)
    changes = action[:,1:] != action[:,:-1]
    assert np.array_equal(changes,np.diff(selected(x,action),axis=1)>0)
    assert np.all(z<=oracle)
    s,a = z[:,3], z[:,-1]
    switched = action[:,3] != action[:,-1]
    assert np.array_equal(switched,selected(x,action)[:,-1]>selected(x,action)[:,3])
    assert np.array_equal(z[:,0],y[:,order[0]])
    loss = (s==1)&(a==0)
    gain = (s==0)&(a==1)
    possible = oracle[:,3].astype(bool)
    omitted = (~possible)&(oracle[:,-1]==1)
    found = omitted&(a==1)
    def rate(test):
        return w@test
    def conditional(event,condition):
        return rate(event*condition)/rate(condition) if condition.any() else None
    events = dict(switch=rate(switched),win=rate(loss),loss=rate(gain),
        flat=rate(switched & (s==a)),points_lost=rate(loss),points_gained=rate(gain),
        headroom=rate(omitted),all_failed=rate(~possible),found=rate(found),
        original_possible=rate(possible),net_if_possible=rate((s-a)*possible),
        damage_given_change=conditional(loss,switched),net_given_possible=conditional(s-a,possible),
        rescue=conditional(found,omitted))
    inc = np.diff(z,axis=1)
    assert np.array_equal(inc[:,3:].sum(1),a-s) and not np.any((inc!=0)&~changes)
    assert abs(rate(loss)-rate(gain)-rate(s-a)) < 1.e-12
    record = dict(events=events,value=w@z,oracle=w@oracle,shuffle=w@((w@y)[action]),
                  marginal_switch=w@changes,marginal_gain=w@(inc>0),marginal_loss=w@(inc<0))
    return z,record


def random_four(x,y,order):
    """Count menus on which each original index beats all others, including ties."""
    t = len(order)
    # Position in descending score order, preserving historical priority.
    rank = (-x[:,order]).argsort(1,kind="stable").argsort(1)
    below = t-1-rank
    table = np.array([math.comb(j,3) for j in range(t)])
    random = table[below]
    # H must be below the winner if the winner is not H itself.
    options = np.array([math.comb(max(0,j-1),2) for j in range(t)])
    forced = options[below]*(below>below[:,0,None])
    forced[:,0] = random[:,0]
    for count,denom in [(random,math.comb(t,4)),(forced,math.comb(t-1,3))]:
        assert (count.sum(1)==denom).all()
        yield (count*y[:,order]).sum(1)/denom


def gaps(y):
    return y[...,1,None]-y[...,[2,0]]


def compress(g,rows):
    """Means indexed by sorted unique origin. Equal mass per origin."""
    groups,indices,n = np.unique(g,return_inverse=True,return_counts=True)
    total = np.zeros((len(groups),rows.shape[1]))
    np.add.at(total,indices.ravel(),rows)
    return list(groups),total/n[:,None]


def verify_forecast(a,b,order,p,w,wb,means,choice,scale,lock,f,check):
    """Fit the historical and out-of-fold forecast on original training rows."""
    which = [0,3,-1]
    hist = winners(order,a.scores[:,:,p])[:,which]
    selected_hist = selected(a.y,hist)
    train = w@selected_hist
    share = train + (wb@means[choice[:,which]] - w@means[hist])
    group_list = sorted(set(a.groups),key=lambda x:sha256(("rank2-forecast-0"+x).encode()).digest())
    folds = {g:i%5 for i,g in enumerate(group_list)}
    fold = np.array([folds[g] for g in a.groups])
    out = np.empty_like(selected_hist)
    for j in range(5):
        valid = fold==j
        _,_,seq,_,judge,_,_ = fit(a.scores[~valid],a.y[~valid],a.groups[~valid])
        act = winners(seq,a.scores[valid,:,judge])[:,which]
        out[valid] = selected(a.y[valid],act)
    forecasts = {}
    for k,v in dict(Training=train,Zero=np.zeros(3),Shares=share,CV=w@out).items():
        forecasts[k] = dict(payoff=100*v,gaps=100*gaps(v),choose=ACTIONS[priority(v)[0]])
    check.check("forecast",forecasts,f["plan"])
    margin = float(means[order[0]]-means[order[1]])
    check.check("forecast",100*margin,f["lead"])
    check.check("forecast",100*scale,f["resolution"])
    switches = dict(Resolution=margin>=scale,Margin=margin>=.05)
    # The two earlier uniform-tie H-vs-O forecasts are frozen inputs.
    for k in ["CV","Training"]:
        hp,op = lock["forecast"]["gaps"][k]
        switches[k] = hp>=op
    check.check("forecast",switches,f["choose_H"])
    _,gap = compress(a.groups,gaps(selected_hist))
    check.check("forecast",gap.var(axis=0,ddof=1),f["variance"])
    check.check("forecast",w@abs(gaps(selected_hist)),f["discordance"])
    check.check("forecast",[len(group_list),len(set(b.groups))],f["counts"])
    return forecasts,switches


def measures(z):
    h,s,a = z[:,[0,3,-1]].T
    return {"H":h,"S":s,"A":a,"S-A":s-a,"S-H":s-h,"A-H":a-h}


def panel(a,b,lock,f,obs,check):
    check.check("locked_forecast",obs["locked_forecast"],f)
    assert a.task == b.task == obs["task"] == f["task"]
    w,mu,order,alt,p,pair,cutoff = fit(a.scores,a.y,a.groups)
    wb,_ = weights(b.groups)
    check.check("historical",mu,lock["means"])
    check.check("historical",pair,lock["training"]["Pair"])
    check.check("historical",cutoff,lock["threshold"])
    assert order[0] == lock["system"] and p == f["judge"] == lock["choices"]["Pair"]
    check.check("historical",order,f["order"])
    fields,scale = rules(a.scores,a.y,b.scores,w,p,lock,check)
    assert set(fields) == set(f["hashes"])
    inputs, profiles, paths = {}, {}, {}
    y = b.y
    oracle = (np.cumsum(y[:,order],axis=1)>0).astype(float)
    def add(name,z):
        for k,v in measures(z).items():
            inputs[name+k] = v
    for k,x in fields.items():
        u = paths[k] = winners(order,x)
        check.check("action_hash",token(u),f["hashes"][k],a.task+"/"+k)
        z,profiles[k] = profile(order,x,y,wb,u,oracle)
        if not k.startswith("Raw"):
            add("" if k=="Pair" else k+"/",z)
    h = np.zeros_like(y)
    h[:,order[0]] = 1
    uniform = [voting(fields[k]) for k in ("Pair","PairOffset","Full")]
    check.check("decision_hash",token(np.stack([h,*uniform],axis=2),"<f8"),lock["decision"])
    x = fields["Pair"]
    forecasts,switches = verify_forecast(a,b,order,p,w,wb,mu,paths["Pair"],scale,lock,f,check)
    tie = np.column_stack([np.sum(voting(x[:,order[:j]])*y[:,order[:j]],axis=1)
                           for j in range(1,len(order)+1)])
    add("UniformTies/",tie)
    add("Oracle/",oracle)
    profiles["uniform_value"] = wb@tie
    profiles["best_raw"] = np.max([profiles[k]["value"] for k in fields if k.startswith("Raw")],axis=0)
    check.check("profiles",profiles,obs["profiles"],a.task)
    for name,score in zip(("Random4","WithH4"),random_four(x,y,order)):
        inputs[name] = score
        inputs["S-"+name] = inputs["S"]-score
    for tag,vote in zip(("UniformPair","UniformPairOffset"),uniform):
        inputs[tag] = (vote*y).sum(1)
    for name,x0 in forecasts.items():
        inputs["Forecast"+name] = inputs[x0["choose"]]
    for name,prefer_history in switches.items():
        inputs["Switch"+name] = inputs["H" if prefer_history else "UniformPairOffset"]
    for k in list(inputs):
        if k.startswith("Switch"):
            competitors = ("H","UniformPair","UniformPairOffset")
            if k!="SwitchMargin":
                inputs[k+"-Margin"] = inputs[k]-inputs["SwitchMargin"]
        elif k.startswith("Forecast"):
            competitors = ACTIONS
        else:
            continue
        for reference in competitors:
            inputs[k+"-"+reference] = inputs[k]-inputs[reference]
    assert set(inputs)==set(obs["statistics"])
    # Near ties are a numerical sensitivity on the identical primary Pair policy.
    left,right = np.tril_indices(len(mu),-1)
    distances = abs(mu[left]-mu[right])
    before = paths["Pair"]
    after = winners(alt,x)
    diff = selected(y,after)-selected(y,before)
    sensitivity = dict(exact_tied_pairs=int(sum(distances==0)),
        additional_near_pairs=int(sum((distances>0)&(distances<=1.e-12))),
        changed_order_positions=(np.flatnonzero(order!=alt)+1).tolist(),
        changed_actions=(after!=before).sum(0).tolist(),
        changed_grades=(diff!=0).sum(0).tolist(),delta_value_curve_pp=(100*(wb@diff)).tolist())
    return inputs,measures(selected(y,after)),sensitivity


def draws(primary, task_values, count=DRAWS, seed=SEED, block=256):
    """Use all primary draws first. Continue over only the new, sorted IDs.

    Each task provides (unique IDs, component means). Replicate zero is the
    point estimate. Common origins use the same draw in every task.
    """
    assert list(primary)==sorted(set(primary))
    needed = set().union(*(set(g) for g,_ in task_values.values()))
    shared = sorted(needed.intersection(primary))
    new = sorted(needed.difference(primary))
    columns = {g:j for j,g in enumerate(shared+new)}
    old_pos = [j for j,g in enumerate(primary) if g in needed]
    index = {k:[columns[g] for g in names] for k,(names,_) in task_values.items()}
    signals = {k:np.empty((count+1,v.shape[1])) for k,(_,v) in task_values.items()}
    for k,(_,v) in task_values.items():
        signals[k][0] = v.mean(0)
    old = np.empty((count,len(shared)))
    rng = np.random.default_rng(seed)
    for offset in range(0,count,block):
        dst = old[offset:offset+block]
        # Advance even if the auxiliary tasks have no shared primary IDs.
        dst[:] = rng.standard_exponential((len(dst),len(primary)))[:,old_pos]
    for offset in range(0,count,block):
        past = old[offset:offset+block]
        weights = np.column_stack([past,rng.standard_exponential((len(past),len(new)))])
        for k,(_,v) in task_values.items():
            x = weights[:,index[k]]
            signals[k][offset+1:offset+1+len(x)] = (x@v)/x.sum(1)[:,None]
    return signals,dict(primary_total=len(primary),reused=len(shared),new=len(new))


def statistics(values):
    """CI uses linear empirical percentiles. Tail bounds use one-based ranks."""
    values = np.asarray(values)
    v = np.sort(values[1:])
    n = len(v)
    assert n>=99 and np.isfinite(values).all()
    def quantile(p):
        h = p*(n-1)
        a = math.floor(h)
        return float(v[a]+(h-a)*(v[a+1]-v[a]))
    return dict(estimate=float(values[0]),ci=[quantile(.025),quantile(.975)],
                low05=float(v[(n+1)//20-1]),low01=float(v[(n+1)//100-1]))


def summarize(keys,paths,columns,plans,obs,check,name):
    """Recompute reported endpoints, decisions and forecast diagnostics."""
    rows = np.array([paths[k][0] for k in keys])
    mean = np.mean([paths[k] for k in keys],axis=0)
    def points(k):
        return rows[:,columns.index(k)]
    stats = {k:statistics(mean[:,j]) for j,k in enumerate(columns)}
    check.check("statistics",stats,obs["statistics"],name)
    truth = np.column_stack([points(k) for k in GAPS])
    delete = {k:np.delete(truth,i,axis=0).mean(0) for i,k in enumerate(keys)} if len(keys)>1 else {}
    check.check("delete",delete,obs["delete"],name)
    positive = all(stats[k]["low05"]>0 for k in GAPS)
    substantial = positive and all(stats[k]["estimate"]>=2 for k in GAPS) and all(
        (v>0).all() for v in delete.values())
    check.check("claims",positive,obs["positive"],name)
    check.check("claims",substantial,obs["substantial"],name)
    forecasts = {}
    for model in plans[keys[0]]["plan"]:
        pred = np.array([plans[k]["plan"][model]["gaps"] for k in keys])
        active = abs(truth)>1.e-9
        forecasts[model] = dict(estimate=pred.mean(0),absolute=abs(pred-truth).mean(0),
            active=active.sum(0),correct=(active&(pred*truth>0)).sum(0))
    check.check("forecast_errors",forecasts,obs["forecast"],name)
    best = np.maximum.reduce([points(k) for k in ACTIONS])
    regret = {k:np.mean(best-points(k)) for k in [*ACTIONS,*["Forecast"+f for f in forecasts]]}
    check.check("regret",regret,obs["regret"],name)
    baseline = np.maximum(points("H"),points("UniformPairOffset"))
    switch = {k:np.mean(baseline-points(k)) for k in ["H","UniformPair","UniformPairOffset",
              *["Switch"+s for s in plans[keys[0]]["choose_H"]]]}
    check.check("switch_regret",switch,obs["switch_regret"],name)
    # Last six columns are for the numerical sensitivity alone.
    extra = {}
    for j,k in enumerate((*ACTIONS,*GAPS,"A-H")):
        alt = statistics(mean[:,len(columns)+j])
        ref = stats[k]
        extra[k] = dict(estimate=alt["estimate"]-ref["estimate"],
                        ci=(np.asarray(alt["ci"])-ref["ci"]).tolist(),
                        low05=alt["low05"]-ref["low05"],low01=alt["low01"]-ref["low01"])
    return extra


def run():
    aux,forecast,obs = read_locks()
    tables,primary = load(aux)
    checks = Checks()
    columns = sorted(obs["panels"]["bbh"]["statistics"])
    sensitivity,components,counts = {},{},{}
    for task,(a,b) in tables.items():
        f = forecast["forecast"][task]
        data,alt,sensitivity[task] = panel(a,b,aux["panels"][a.name],f,obs["panels"][task],checks)
        assert set(columns)==set(data)
        matrix = np.column_stack([data[k] for k in columns]+[alt[k] for k in (*ACTIONS,*GAPS,"A-H")])
        components[task] = compress(b.groups,100.*matrix)
        counts[task] = dict(history=len(a.y),assessment=len(b.y),groups=len(components[task][0]),
                            historical_pair=f["judge"],systems=len(b.systems))
        print("replayed",task,flush=True)
    # All input variances and group counts were independently verified in panel().
    from statistics import NormalDist
    size = np.array([counts[k]["groups"] for k in FIVE])
    scale = (NormalDist().inv_cdf(.95)+NormalDist().inv_cdf(.90))*100/len(FIVE)
    def detectable(v):
        return np.sqrt(np.sum(v/size[:,None],axis=0))*scale
    variance = np.array([forecast["forecast"][k]["variance"] for k in FIVE])
    power = dict(linked=int(size.sum()),empirical=detectable(variance))
    for rate in (.05,.15,.30,1.):
        power[str(rate)] = detectable(np.full_like(variance,rate))
    checks.check("power",power,forecast["power"])
    paths,coverage = draws(primary,components)
    deltas = {}
    for task in TASKS:
        deltas[task] = summarize((task,),paths,columns,forecast["forecast"],obs["panels"][task],checks,task)
    for label,keys in [("five",FIVE),("three",THREE)]:
        deltas[label] = summarize(keys,paths,columns,forecast["forecast"],obs["summary"][label],checks,label)
    assert checks.counts["action_hash"] == checks.counts["order_hash"] == len(TASKS)*8
    assert checks.counts["decision_hash"] == len(TASKS)
    read_locks()
    return dict(code=sha(Path(__file__)),pins=PINS,seed=SEED,draws=DRAWS,panels=counts,groups=coverage,
        counts=dict(checks.counts),maximum_errors=dict(checks.errors),digest=checks.digest.hexdigest(),
        numerical_sensitivity=dict(rule="Prefer earlier index for all historical means within 1e-12 of the current maximum.",
            panels=sensitivity,delta_pp=deltas,
            units="Changes from registered Pair results in percentage points. CI entries are changes in endpoints."))


def main():
    os.umask(0o077)
    job = os.environ["SLURM_JOB_ID"]
    dest = Path(os.environ["RANK_PRIVATE"])
    assert job.isdigit() and dest.resolve()==(ROOT/".bench/rank2"/job).resolve()
    result = run()
    tmp = dest/"expansion_replay.tmp"
    tmp.write_text(json.dumps(dict(job=job,**result),indent=2,allow_nan=False)+"\n")
    tmp.replace(dest/"expansion_replay.json")
    print("PASS",result["counts"],result["maximum_errors"])


if __name__=="__main__":
    main()
