"""Experiments that vary the identity, position and prevalence of exceptions."""
import numpy as np
COUNTS=("copy_X","pixel_X","pixel_all","pixel_M","other_pixel_X","valid")
POLICIES=("Early","Rate","Momentum","Loss","Scaled","X","X3","LL3")
QUANTILES=("min","p10","median","p90","max")
def validate(api,tag="sample",mode="sample"):
    z=api["result"]("1107/"+tag)
    assert z["mode"]==mode and z["predictions"]=="all"
    lock=api["result"]("1108/all")["values"]
    anchor=api["result"]("1106/seven")["report"]
    subject=None
    for m in z["models"]:
        u=z["results"][m]
        for arm,ctrl in (("Min","Min"),("One","One")):
            assert set(u["repeats"][arm]["unique"].values())=={1}
            record=u["repeats"][arm]["runs"][0]
            assert np.isclose(record["metrics"]["pixel_all"],anchor[ctrl]["levels"]["pixel_all"]["by_fit"][api["MODELS"].index(m)])
        values=u["records"]
        keys=[t["case"]["index"] for t in values]
        assert 107 not in keys and len(set(keys))==len(keys)==(228 if mode=="census" else 24)
        compare=[t["case"] for t in values[:24]]
        if subject is None:subject=compare
        assert compare==subject
        for edit in ("width","height","background","size"):
            assert sum(t["edit"]==edit for t in subject)==6
        assert set(keys)<=set(map(int,lock[m]["coef"]))
        assert u["restored"]==(lock[m]["trained"]==u["repeats"]["Min"]["runs"][0]["trained"])
        for f in COUNTS:
            base=u["repeats"]["Min"]["runs"][0]["metrics"][f]
            shifts=np.array([v["change"][f] for v in values])
            assert np.allclose(shifts,(np.array([v["metrics"][f] for v in values])-base)*(-1 if f=="copy_X" else 1))
            q=u[mode][f]
            assert np.allclose([q[k] for k in QUANTILES],np.quantile(shifts,[0,.1,.5,.9,1]))
            assert np.isclose(q["mean"],shifts.mean()) and q["up10"]==(shifts>=10-1e-8).sum()
        for target in ("pixel_all","copy_X"):
            scores=u["forecast" if mode=="census" else "sampleForecast"][target]
            for subset,info in scores.items():
                truth=np.array([v["metrics"][target] if target=="pixel_all" else v["change"][target] for v in values])
                t=np.array([v["case"]["step"] for v in values]);i,j=np.triu_indices(len(t),1)
                if subset=="within":
                    keep=t[i]==t[j];i,j=i[keep],j[keep]
                sign=np.sign(truth[i]-truth[j])
                assert info["n"]==len(sign) and info["ties"]==(sign==0).sum()
                for score in POLICIES:
                    ranks=info["scores"][score]
                    x=np.array([lock[m]["coef"][str(k)][score] for k in keys])
                    agreement=sign*np.sign(x[i]-x[j])
                    arg=min(range(len(keys)),key=lambda k:(-x[k],keys[k]))
                    assert np.isclose(agreement.mean()*.5+.5,ranks["concordance"])
                    assert ranks["index"]==keys[arg] and np.isclose(truth[arg],ranks["score"])
    return z
def sample_tables(api,tag="sample"):
    table,row,show=[api[k] for k in ("table","row","show")]
    z=validate(api,tag)
    lookup=dict(zip(api["MODELS"],api["LABEL"]))
    effects=[];choices=[];forecasts=[]
    for m in z["models"]:
        name=lookup[m];u=z["results"][m];q=u["sample"]
        q1=q["copy_X"];q2=q["pixel_all"]
        effects.append(row(name,show(u["change107"]["copy_X"]),*(show(q1[k]) for k in QUANTILES),q1["up10"],
            show(q2["min"]),show(q2["median"]),show(q2["max"])))
        y=u["sampleForecast"]["pixel_all"]["all"]
        scores=y["scores"]
        forecasts.append(row(name,*(show(100*scores[s]["concordance"]) for s in POLICIES),show(100*y["ceiling"])))
        choices.append(row(name,show(y["uniform"]),*(show(scores[s]["score"]) for s in ("Early","Loss","Scaled","X","X3","LL3")),
                           show(y["best"])))
    table("choices",choices);table("ranks",forecasts);table("singles",effects)
def census_tables(api):
    u=validate(api,"granite","census")["results"]["gr8"]
    show,table,row=[api[k] for k in ("show","table","row")]
    levels=[];forecast=[]
    for name,block in [("All eligible",u["including"]),("Other",u["census"]),
                       *[(k.capitalize(),u["by_edit"][k]) for k in ("width","height","background","size")]]:
        for label,metric in (("Copy reduction","copy_X"),("All eight","pixel_all")):
            q=block[metric]
            levels.append(row(name,label,q["n"],show(q["mean"]),*(show(q[k]) for k in QUANTILES),q["up10"],q["down10"]))
    for label,metric in (("All eight","pixel_all"),("Copy reduction","copy_X")):
        for range_label,key in (("Same step","within"),("All","all")):
            info=u["forecast"][metric][key]
            forecast.append(row(label,range_label,f"{info['n']:,}",info["ties"],*(show(100*info["scores"][s]["concordance"]) for s in ("Early","Loss","X","X3","LL3")),show(100*info["ceiling"])))
    table("censusdist",levels);table("censusforecast",forecast)
def schedules(api,tag="seven"):
    row,entry,table,show=[api[k] for k in ("row","entry","table","show")]
    z=api["result"]("1127/"+tag)
    assert z["students"]==api["MODELS"]
    schedules=[];by_student=[]
    for i,order in enumerate(z["orders"]):
        panel=z["schedules"][order]
        (step,count),={(entry0[order]["step"],entry0[order]["n"]) for entry0 in z["checks"].values()}
        for k in ("Agree","One","Coin","Fresh"):
            n={"Agree":0,"One":1,"Coin":103,"Fresh":count}[k]
            schedules.append(row(i+1,step,k,n,*(entry(panel[k],name,n=2) for name in
                ("copy_X","pixel_X","other_pixel_X","pixel_M","pixel_all","valid"))))
    for name,k in zip(api["LABEL"],range(len(api["MODELS"]))):
        levels=z["report"]
        for arm in ("Agree","Coin","Fresh","One"):
            scores=levels[arm]["levels"]
            for metric in ("pixel_all","copy_X","other_pixel_X","pixel_X"):
                per_order=[z["schedules"][order][arm]["levels"][metric]["by_fit"][k] for order in z["orders"]]
                assert np.isclose(np.mean(per_order),scores[metric]["by_fit"][k],atol=2e-5)
            if arm=="Agree" and len(z["orders"])==4:
                freq=[scores["wrong_"+str(j)]["by_fit"][k] for j in range(5)]
                assert np.isclose(sum(freq),100) and np.isclose(np.dot(np.arange(5),freq)/4,scores["other_pixel_X"]["by_fit"][k])
                by_student.append(row(name,*(show(t) for t in freq),*(entry(levels[arm0],"pixel_all",k) for arm0 in ("Agree","One","Coin","Fresh"))))
    table("reshuffled",schedules)
    if by_student:table("stability",by_student)
def graphics(api,plt,save):
    from matplotlib.lines import Line2D
    m=api["result"]("1107/granite")["results"]["gr8"]
    x=m["records"]
    fig,axs=plt.subplots(1,2,figsize=(6.35,2.68))
    fig.subplots_adjust(left=.070,right=.986,bottom=.181,top=.708,wspace=.225)
    edits=[("width","o",api["TEAL"]),("height","s",api["BLUE"]),("size","^","#835499"),
           ("background","D",api["WARM"])]
    handles=[Line2D([],[],marker=shape,color=ink,linestyle="",label=key.capitalize(),
                ms=5,mew=.35,mec="white") for key,shape,ink in edits]
    for ax,title,key in zip(axs,("Less copying on conflicts","Gain on all eight images"),("copy_X","pixel_all")):
        ax.set_title(title,fontsize=9,pad=7,fontweight="bold")
        ax.set_xlim(.1,64)
        ax.set_xticks([1,10,20,30,40,50,60])
        ax.set_xlabel("Update containing the changed pair",fontsize=8)
        ax.set_axisbelow(True);ax.grid(axis="y",lw=.75,color=api["FADE"])
        ax.tick_params(axis="both",length=0,pad=3,labelsize=8)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.axhline(0,color=api["MID"],lw=.65,zorder=1)
        for name,shape,ink in edits:
            part=[z for z in x if z["case"]["edit"]==name]
            ax.scatter([z["case"]["step"] for z in part],[z["change"][key] for z in part],
                       marker=shape,color=ink,edgecolor="white",linewidth=.32,s=12,alpha=.85,zorder=2)
        ax.scatter([18],[m["change107"][key]],marker="*",color=api["INK"],s=92,edgecolor="white",linewidth=.55,zorder=5)
    handles.append(Line2D([],[],marker="*",ms=8,color=api["INK"],linestyle="",label="Original example"))
    fig.legend(handles=handles,ncol=5,fontsize=8.2,loc="upper center",bbox_to_anchor=(.51,1.009),
               frameon=False,columnspacing=1,handletextpad=.32,handlelength=1.1)
    save(fig,"census")


def within_tables(api):
    from itertools import combinations
    row,show,table=[api[k] for k in ("row","show","table")]
    z=api["result"]("1135/granite")
    c=api["result"]("1107/granite")
    assert z["census"]==c["job"]
    raw={r["case"]["index"]:r for r in c["results"]["gr8"]["records"]}
    groups={}
    for i,r in raw.items():groups.setdefault(r["case"]["step"],[]).append(i)
    choices={int(k):v for k,v in z["selected"].items()}
    assert set(choices)=={s for s,v in groups.items() if len(v)>1}
    for step,choice in choices.items():
        ids=choice["ids"]
        assert sorted(groups[step])==ids
        for rule,i in choice["chosen"].items():
            def score(j):
                return raw[j]["metrics"]["pixel_all"] if rule=="Oracle" else z["scores"][str(j)][rule]
            assert i==min(ids,key=lambda j:(-score(j),j))
    for mode in ("contrasts","same"):
        pool=z[mode]
        pairs={(i,j) for v in choices.values() for i,j in combinations(v["ids"],2)
              if mode=="contrasts" or raw[i]["case"]["edit"]==raw[j]["case"]["edit"]}
        assert len(pairs)==pool["n"]==len(pool["detail"])
        assert pairs=={(v["left"],v["right"]) for v in pool["detail"]}
        for k in COUNTS:
            diffs=[abs(raw[i]["metrics"][k]-raw[j]["metrics"][k]) for i,j in pairs]
            rec=pool["stats"][k]["pair"]
            assert np.allclose([rec[k] for k in ("mean","median","p90","largest")],
                               [np.mean(diffs),np.median(diffs),np.quantile(diffs,.9),max(diffs)])
    rows=[]
    for k,label in (("pixel_all","All eight"),("regions","Changed regions"),("pixel_X","Correct X"),
                    ("copy_X","Copies X"),("other_pixel_X","Opposite X"),("switch","Reversals X"),
                    ("pixel_M","Correct M"),("valid","Valid")):
        v=z["contrasts"]["stats"][k]
        rows.append(row(label,*(show(v["pair"][col],2) for col in ("mean","median","p90","largest")),
                        v["pair"]["up10"],show(v["step"]["mean"],2),show(z["same"]["stats"][k]["pair"]["mean"],2)))
    table("within",rows)
    rows=[]
    for rule,label in (("Uniform","Uniform"),("Shared","Initial, seven"),("Self","Initial, Granite"),
                       ("Loss","Loss"),("X3",r"$X_3$"),("Oracle","Best")):
        rec=z["report"][rule]["levels"]
        for k,v in rec.items():
            def observed(i):return raw[i]["metrics"][k]
            vals=[observed(x["chosen"][rule]) if rule!="Uniform" else np.mean([observed(i) for i in x["ids"]])
                  for x in choices.values()]
            assert np.isclose(np.mean(vals),v["mean"],atol=.00001)
        contrast=["--","--"]
        if rule!="Uniform":
            t=z["report"][rule+"-Uniform"]["levels"]["pixel_all"]
            contrast=[show(t["mean"],2),"["+show(t["lo"],2)+", "+show(t["hi"],2)+"]"]
        rows.append(row(label,show(rec["pixel_all"]["mean"],2),*contrast,
                        *(show(rec[k]["mean"],2) for k in ("copy_X","pixel_X","pixel_M","valid"))))
    table("stepchoice",rows)
