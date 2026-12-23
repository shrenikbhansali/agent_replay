"""Numerical evidence on transfer through successful prompt sets. Requires no model inference."""
import numpy as np

POLICIES=("primary","stress")

def tables(api):
    result,table,row,entry,show,load=[api[k] for k in ("result","table","row","entry","show","load")]
    order=["o37","olmo7","gr8","phi14","olmo13"]
    labels=dict(zip(api["MODELS"],api["LABEL"],strict=True))
    design=load(api["P"]/"1128/locked.json")["plan"]
    assert design["edits"]==117 and len(design["groups"])==64
    original=result("1128/primary")
    by_teacher=[];by_student=[];by_rule=[];accuracy=[];approval=[]
    for tag in POLICIES:
        z=result("1128/"+tag)
        u=result("1136/"+tag)
        assert u["source"]==z["job"] and z["students"]==u["students"]==order
        assert z["teachers"]==original["teachers"] and z["reference"]==original["reference"]
        plan=design["selected"][z["policy"]]
        name={"primary":"Coin","stress":"Prefer"}[tag]
        assert np.sum(np.asarray(plan["choices"]["O"])!=np.asarray(plan["choices"]["M"]))==plan["differs"]
        for k in "MO":
            assert np.array_equal(np.sum(plan["choices"][k],0),plan["counts"][k])
            approval.append(row(name,k,*plan["counts"][k],sum(plan["counts"][k])))
        for m in order:
            x=z["checks"][m]
            assert x["common"]==original["checks"][m]["common"]
            bill=x["common"]["cost"]
            assert bill["steps"]==64 and bill["nonzero"]==bill["mass"]==512 and bill["n"]==1024
            for k in "MO":assert x["arms"][k]["different"]==sum(plan["counts"][k])
            assert x["arms"]["M"]["steps"]!=x["arms"]["O"]["steps"]
        y=z["conditions"]["behavior"]
        assert y["supported"] and y["draws"]==10000
        diff=y["results"]["other_pixel"];both=diff["balanced"]
        alt=z["conditions"]["language"]["results"]["other_pixel"]["balanced"]
        dec=u["report"]["other_pixel"]["edit"]
        for k in "MO":
            n=y["counts"][k]["calls"];a,b=[diff[k][v]["mean"] for v in "MO"]
            v=diff[k]["own_minus_other"]
            assert np.isclose((1 if k=="M" else -1)*(a-b),v["mean"])
            assert n==dec[k]["count"] and np.isclose(v["mean"],dec[k]["observed"])
            if tag=="primary":by_teacher.append(row(k,f"{n:,}",show(a),show(b),show(v["mean"])))
        cols=[diff[k]["own_minus_other"]["by_fit"] for k in "MO"]
        assert np.allclose(np.mean(cols,0),both["by_fit"])
        assert np.isclose(dec["balanced"]["observed"],both["mean"])
        for i,m in enumerate(order):
            by_student.append(row(name,labels[m],*(show(v[i]) for v in cols),show(both["by_fit"][i]),
                 show(dec["balanced"]["by_fit"][i]),*(entry(z["report"][k],"all32",i) for k in "MO")))
        by_rule.append(row(name,plan["differs"],show(both["mean"],2),show(both["lo"],2),show(both["hi"],2),
                show(alt["mean"],2),show(dec["balanced"]["expected"],2),show(dec["balanced"]["excess"],2)))
        for k in "MO":
            fields=("pixel_match","pixel_change","pixel","other_pixel","valid","all32")
            if tag=="primary":accuracy.append(row("Teacher",k,*(show(z["reference"][k][f]) for f in fields)))
            accuracy.append(row(name,k,*(entry(z["report"][k],f) for f in fields)))
    for key,body in (("teachererrors",by_teacher),("teacheracc",accuracy),("teacherstudents",by_student),
                     ("teacherrule",by_rule),("teacherchoice",approval)):
        table(key,body)

    unfiltered(api,original,labels)
    bridge(api,original,design['selected']['Random'])

FOLLOWUP=("Full","Once")
def unfiltered(api,original,labels):
    result,table,row,entry,show=[api[k] for k in ("result","table","row","entry","show")]
    histories=result("1139/locked")["plan"]["rules"]
    figures=[];panel=[]
    for policy in FOLLOWUP:
        plan=histories[policy]
        z=result("1139/"+policy.lower())
        assert z["policy"]==policy
        for key in ("students","teachers","reference"):assert z[key]==original[key]
        at=z["conditions"]["behavior"]
        assert at["counts"]==original["conditions"]["behavior"]["counts"] and at["draws"]==10000
        arms=plan["by_teacher"]
        assert 2*plan["both"]+plan["decisions"]==sum(y["approved"] for y in arms.values())
        contrast=at["results"]["other_pixel"]
        mean=contrast["balanced"]
        residual=z["alignment"]["other_pixel"]["balanced"]
        assert np.isclose(mean["mean"],residual["observed"])
        assert np.isclose(mean["mean"]-residual["expected"],residual["excess"])
        cols=[contrast[k]["own_minus_other"] for k in "MO"]
        assert np.allclose(np.mean([v["by_fit"] for v in cols],0),mean["by_fit"])
        figures.append(row(policy,*(f"{arms[k]['approved']:,}" for k in "MO"),f"{plan['both']:,}",
                    *(show(v["mean"],2) for v in cols),show(mean["mean"],2),
                    "["+show(mean["lo"],2)+", "+show(mean["hi"],2)+"]",show(residual["excess"],2)))
        for i,m in enumerate(z["students"]):
            checks=z["checks"][m]["arms"]
            for k in "MO":
                arm=checks[k];t=arms[k]
                assert arm["cost"]["n"]==2048 and arm["cost"]["nonzero"]==t["approved"]
                assert np.isclose(arm["cost"]["mass"],t["mass"]) and arm["masses"]==t["pair_answer"]
            if policy=="Unit":assert checks["M"]["masses"]==checks["O"]["masses"]
            panel.append(row(policy,labels[m],*(show(v["by_fit"][i],2) for v in cols),show(mean["by_fit"][i],2),
                      *(entry(z["report"][k],metric,i,1) for metric in ("pixel","all32") for k in "MO")))
    table("unrestricted",figures)
    table("unrestrictedfits",panel)


def bridge(api,original,reference):
    result,table,row,entry,show=[api[k] for k in ("result","table","row","entry","show")]
    z=result("1137/bridge")
    assert z["endpoints"]==original["checks"] and z["students"]==original["students"]
    plan=api["load"](api["P"]/"1137/locked.json")["plans"]["Bridge"]
    choice={k:np.asarray(v) for p in (reference,plan) for k,v in p["choices"].items()}
    match=[0,3]; change=[1,2]
    assert all(c.shape==(64,4) for c in choice.values())
    for k,cols in [("M",match),("O",change)]:
        assert np.array_equal(choice["B"][:,cols],choice[k][:,cols])
    assert len(plan["eligible"])==10
    for k,n in [("S",10),("F",1)]:
        diff=choice["B"]!=choice[k]
        assert sorted(np.where(diff.all(1))[0]+1)==plan["eligible"][:n] and diff.sum()==4*n
    # Each retained wording and its complement. Verify all four projections in each step.
    def triples(batch):
        rows=np.array([(i//2,i%2,t,t^int(v)) for i,v in enumerate(batch) for t in (0,1)])
        return [sorted(map(tuple,np.delete(rows,j,axis=1))) for j in range(4)]
    assert all(triples(b)==triples(f)==triples(s) for b,f,s in zip(*[choice[k] for k in "BFS"]))
    assert z["conditions"]["M-O"]["results"]["other_pixel"]==original["conditions"]["behavior"]["results"]["other_pixel"]
    effects={};out=[]
    for tag in ("M-O","M-B","B-O","B-F","B-S","S-O"):
        a,b=tag.split("-");n=int(np.sum(choice[a]!=choice[b]))
        c=z["conditions"][tag]
        assert c["counts"]==original["conditions"]["behavior"]["counts"] and c["draws"]==10000
        t=c["results"]["other_pixel"]
        v=t["balanced"];u=[t[k]["own_minus_other"] for k in "MO"]
        effects[tag]=np.array([r["by_fit"] for r in u])
        assert np.allclose(effects[tag].mean(0),v["by_fit"])
        out.append(row(a,b,n,*(show(r["mean"],2) for r in u),*(show(v[k],2) for k in ("mean","lo","hi")),
              *(entry(z["report"][tag],m,n=2) for m in ("pixel_match","pixel_change"))))
    assert np.allclose(effects["M-O"],effects["M-B"]+effects["B-O"])
    assert np.allclose(effects["B-O"],effects["B-S"]+effects["S-O"])
    table("intermediate",out)
