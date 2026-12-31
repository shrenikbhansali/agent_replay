"""Secondary stress checks on the predeclared evidence contrast and its costs."""
from itertools import product
from math import comb
import numpy as np

from rank2 import hotpot_panel as p, hotpot_decision as d
from rank2.hotpot_stats import Cluster

# Rounded model sizes from the public names. Count each generator once.
BILLIONS=dict(zip(p.SYSTEMS+p.TAGS,(8,7,7,13,14,8,1.7,7,24,32,14)))


def _combine(parts):
    names=set(parts[0])
    assert all(set(s)==names for s in parts)
    return {k:float(np.mean([r[k] for r in parts])) for k in sorted(names)}


def costs(data,seq):
    """Raw uncached prices and item-local exact-token caching at the judge."""
    n=len(data["groups"])
    stats=data["stats"]
    avg=lambda s,k,var:float(stats[s,k,var].mean())
    out={}
    for g,t,j,k in product(p.MODES,p.ARMS,p.TAGS,(4,8)):
        menu=[p.SYSTEMS[i] for i in seq[:k]]
        tok=data["cost"][g+t,j,"tokens"][:,seq[:k]]
        ids=data["cost"][g+t,j,"ref"][:,seq[:k]]
        first=np.ones_like(ids,bool)
        for col in range(1,k):
            first[:,col]=(ids[:,col,None]!=ids[:,:col]).all(1)
        assert tok.shape==(n,k)
        context="q" if g=="c" else "r"
        prompt=np.array([avg(s,context,"prompt") for s in menu])
        gen=np.array([avg(s,context,"new") for s in menu])
        total=prompt+gen
        size=np.array([BILLIONS[s] for s in menu])
        verdict=tok.sum()/n
        cached=(tok*first).sum()/n
        out[g+t+str(k)+"/"+j]=dict(
            prompt=float(prompt.sum()),decode=float(gen.sum()),verdict=float(verdict),
            tokens=float(total.sum()+verdict),calls=2*k,displays=k*(int(g=="o")+int(t=="r")),
            billion_parameter_tokens=float(total@size+BILLIONS[j]*verdict),
            cached_calls=float(k+first.sum()/n),cached_verdict=float(cached),
            cached_tokens=float(total.sum()+cached),
            cached_billion_parameter_tokens=float(total@size+BILLIONS[j]*cached))
    for j,k in product(p.TAGS,p.ARMS):
        prompt,gen=avg(j,k,"prompt"),avg(j,k,"new")
        out["solve_"+k+"/"+j]=dict(prompt=prompt,decode=gen,tokens=prompt+gen,calls=1,
            displays=int(k=="r"),billion_parameter_tokens=BILLIONS[j]*(prompt+gen))
    for stem in sorted({s.split("/")[0] for s in out}):
        out[stem]=_combine([out[stem+"/"+t] for t in p.TAGS])
    return out


def _format(v):
    return dict(n=len(v),mean=float(np.mean(v)) if len(v) else None)


def responses(data,y):
    result={}
    for j,t in enumerate(p.SYSTEMS+p.TAGS):
        for a,k in enumerate("qr" if j<8 else "qre"):
            z=y["answers"][:,j,a] if j<8 else y["direct"][:,j-8,a]
            stats=data["stats"]
            short=~stats[t,k,"cutoff"]
            result[t+"/"+k]=dict(all=_format(z),stopped=_format(z[short]),capped=_format(z[~short]),
                **{v:float(stats[t,k,v].mean()) for v in ("prompt","new","multiline","empty","cutoff")})
    return result


def tokenizer(data,y,stats):
    rows={}
    for j,k in enumerate(p.ARMS):
        original=y["direct"][:,p.TAGS.index("ms24"),j]
        old,fixed=y["pairs"][:,j,:].T
        ix=data["changed"][:,j]
        assert np.all((old[~ix]==original[~ix])&(fixed[~ix]==original[~ix]))
        contrasts=dict(rebatch=old-original,tokenizer=fixed-old,combined=fixed-original)
        rows[k]=dict(all=stats.stats(contrasts),matched={s:_format(v[ix]) for s,v in contrasts.items()})
    return rows


def _alternatives(data,y,picks,seq,receipt):
    """Pointwise mechanism checks and other ways of restricting access."""
    cube=d.score_cube(data)
    n=len(y["answers"])
    yy=d.vector(y)
    raw=d.levels(picks,y,by_judge=True)
    out={}
    weights=np.array([comb(7-i,3) if i<=4 else 0 for i in range(8)])/comb(8,4)
    assert abs(weights.sum()-1)<1.e-14
    for a,g in enumerate(p.MODES):
        pay=y["answers"][:,:,a][:,seq]
        for k in (4,8):
            out[g+str(k)+"/oracle"]=pay[:,:k].max(1)
            out[g+str(k)+"/uniform"]=pay[:,:k].mean(1)
        out[g+"/delta/oracle"]=out[g+"8/oracle"]-out[g+"4/oracle"]
        out[g+"/delta/uniform"]=out[g+"8/uniform"]-out[g+"4/uniform"]
        for b,z in enumerate(p.ARMS):
            src=g+z
            # Insert a priority tie break by stable sorting the menu.
            scored=cube[:,:,:,:,b][:,:,:,a][:,:,seq]
            ids=np.argsort(-scored,axis=2,kind="stable")
            sorted_y=pay[np.arange(n)[:,None,None],ids]
            lottery={}
            for k in (4,8):
                level=src+str(k)
                top=scored[:,:,:k]
                tied=top==top.max(2,keepdims=True)
                lottery[k]=np.mean((tied*pay[:,None,:k]).sum(2)/tied.sum(2),1)
                out[level+"/lottery"]=lottery[k]
                out[level+"/tied"]=(tied.sum(2)>1).mean(1)
                out[level+"/gap_to_oracle"]=out[g+str(k)+"/oracle"]-raw[level].mean(1)
                for j,t in enumerate(p.TAGS):
                    out[level+"/"+t]=raw[level][:,j]
            assert np.array_equal(sorted_y[:,:,0],raw[src+"8"])
            prior=raw[src+"4"]
            final=raw[src+"8"]
            delta=final-prior
            entered=ids[:,:,0]>=4
            assert not np.any((delta!=0)&~entered)
            assert np.array_equal((picks[src+'8']!=picks[src+'4']),entered)
            out[src+"/lottery/delta"]=lottery[8]-lottery[4]
            out[src+"/random4"]=np.mean(sorted_y@weights,1)
            out[src+"/random_delta"]=final.mean(1)-out[src+"/random4"]
            out[src+"/delta"]=delta.mean(1)
            out[src+"/enter"]=entered.mean(1)
            out[src+"/repair"]=np.maximum(delta,0).mean(1)
            out[src+"/damage"]=np.maximum(-delta,0).mean(1)
            out[src+"/direct_gap"]=np.mean(final-raw["solve_"+z],1)
            best=receipt["best"][src+"8"]
            out[src+"/best"]=final[:,best]
            out[src+"/best/delta"]=delta[:,best]
            for j,t in enumerate(p.TAGS):
                out[src+"/delta/"+t]=delta[:,j]
            assert np.max(np.abs(out[src+"/repair"]-out[src+"/damage"]-out[src+"/delta"]))<1.e-12
    for pair in ["cr-cq","oq-cq","or-oq","ce-cr","oe-or","or-cr","cr-oq","or-cq"]:
        a,b=pair.split("-")
        for suffix in ("/delta","/lottery/delta","/random_delta","8/lottery","/best/delta","/best"):
            out[pair+suffix]=out[a+suffix]-out[b+suffix]
        for k in ("4","8"):
            out[pair+"/"+k]=(raw[a+k]-raw[b+k]).mean(1)
    out["oracle_C-OQ"]=out["c8/oracle"]-raw["oq8"].mean(1)
    assert np.all(out["oracle_C-OQ"]>=out["cr-oq/8"]-1.e-12)
    return out


def frequencies(picks):
    return {k:(np.bincount((ids//2).ravel(),minlength=8)/ids.size).tolist()
            for k,ids in picks.items() if k[-1] in "48"}


def omit(data,y,seq):
    cube=d.score_cube(data)
    out={}
    for omit in range(8):
        menu=seq[seq!=omit]
        levels={}
        for src in ("cr","oq","cq"):
            a,b=p.MODES.index(src[0]),p.ARMS.index(src[1])
            scored=cube[:,:,:,:,b][:,:,:,a][:,:,menu]
            for k in (4,7):
                ids=menu[np.argmax(scored[:,:,:k],2)]
                levels[src+str(k)]=y["answers"][np.arange(len(ids))[:,None],ids,a].mean(1)
        delta={s:levels[s+"7"]-levels[s+"4"] for s in ("cr","oq","cq")}
        prefix=p.SYSTEMS[omit]+"/"
        out[prefix+"I"]=delta["cr"]-delta["oq"]
        out[prefix+"D_CR"]=delta["cr"]
        out[prefix+"D_CR-CQ"]=delta["cr"]-delta["cq"]
        out[prefix+"CR-OQ"]=levels["cr7"]-levels["oq7"]
    return out


def subsets(data,rows):
    filters={"hits_"+str(i):data["hits"]==i for i in range(3)}
    filters.update({k:data["types"]==k for k in ("bridge","comparison")})
    filters.update(no_distractor_link=~data["extra"],no_near=~data["near"])
    result={}
    for k,ix in filters.items():
        if len(set(data["groups"][ix]))<2:
            continue
        cluster=Cluster(data["groups"][ix])
        result[k]=dict(n=int(ix.sum()),groups=cluster.g,stats=cluster.stats({s:v[ix] for s,v in rows.items()}))
    return result


def diagnose(data,y,picks,receipt,seq,cluster):
    levels=d.levels(picks,y)
    primary=d.contrast(levels)
    rows=_alternatives(data,y,picks,seq,receipt)
    by_judge=d.contrast(d.levels(picks,y,by_judge=True))
    for k,v in by_judge.items():
        for j,t in enumerate(p.TAGS):
            rows[k+"/"+t]=v[:,j]
    subset=dict(primary,**{k:rows[k] for k in ("or-oq/delta","ce-cr/delta","oe-or/delta",
                  "ce-cr/8","oe-or/8","c8/oracle","o8/oracle","oracle_C-OQ")})
    subset.update({k:levels[k] for k in ("cr8","oq8","cq8","or8","ce8","oe8","solve_r","solve_e")})
    return dict(alternatives=cluster.stats(rows),omissions=cluster.stats(omit(data,y,seq)),
                subsets=subsets(data,subset),responses=responses(data,y),
                tokenizer=tokenizer(data,y,cluster))


def order_stability(train,history,data,assessment,draws=2048):
    """Sensitivity only. Refit common and single priorities on resampled history.
    Contrast on the fixed assessment and with an independent component redraw.
    No refit of learned models or assignment optimizations.
    """
    rng=np.random.default_rng(p.SEED+1)
    hs=Cluster(train["groups"])
    ts=Cluster(data["groups"])
    hist=history["answers"].reshape(len(train["groups"]),16)
    tables=hs.totals(dict(enumerate(hist.T))).astype("<i8")
    weights=rng.multinomial(hs.g,np.full(hs.g,1/hs.g),draws)
    totals=(weights@tables).reshape(draws,8,2)
    orders=np.argsort(-totals.sum(2),axis=1,kind="stable")
    singles=totals[:,:,1].argmax(1)
    keys,inv=np.unique(np.column_stack([orders,singles]),axis=0,return_inverse=True)
    classes=d.labels(data)
    scores=np.empty((draws,len(d.SIGNS),2))
    for i,row in enumerate(keys):
        picks=d.choose(data,row[:8],row[8],classes=classes)
        S=ts.totals(d.contrast(d.levels(picks,assessment)))
        hit=inv==i
        scores[hit,:,0]=S.sum(0)/ts.n
        indices=np.where(hit)[0]
        for start in range(0,len(indices),128):
            sl=indices[start:start+128]
            w=rng.multinomial(ts.g,np.full(ts.g,1/ts.g),len(sl))
            scores[sl,:,1]=(w@S)/(w@ts.size)[:,None]
    seq,single=d.order(history["answers"])
    report=dict(draws=draws,seed=p.SEED+1,distinct=len(keys),
                same_incumbents=float((np.sort(orders[:,:4],axis=1)==np.sort(seq[:4])).all(1).mean()),
                same_order=float((orders==seq).all(1).mean()),same_single=float((singles==single).mean()))
    for a,s in enumerate(("history","both")):
        report[s]=dict(zip(d.SIGNS,np.quantile(scores[:,:,a],[.025,.5,.975],axis=0).T.tolist()))
    return report
