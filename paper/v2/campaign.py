"""Second manuscript. Pair the held-out estimates with their frozen forecasts."""
import json
import numpy as np

NEW = {"kaggle": "KaggleDBQA", "wiki": "WikiSQL"}
TOOLS = {"bfcl": "BFCL", "api": "API-Bank", "simple_python": "Simple", "multiple": "Multiple"}
SEEDS = [119301, 119302, 119303]


def verify(d, audit):
    index = json.loads(audit.INDEX.read_text())
    assert d["fresh"]["forecasts"] == index["locked"]["sha256"]
    assert d["fresh"]["seeds"] == d["modes"]["seeds"] == SEEDS
    for key, cell in d["fresh"]["cells"].items():
        lock = d["locked"]["cells"][key]
        assert cell["forecast"]["predictions"] == lock["predictions"]
        assert cell["conflicts"] == lock["counts"]["conflicts"]
        v = cell["comparisons"]["conflict"]
        audit.close(v["D"]["mean"], (v["D_first"]["mean"]-v["D_last"]["mean"])/2)
    for label in ("gap", "copy", "zero", "constant"):
        err = [abs(c["forecast"]["predictions"][label]-c["forecast"]["observed"]["H"]["mean"])
               for c in d["fresh"]["cells"].values()]
        audit.close(np.mean(err), d["fresh"]["forecast_comparison"]["mae"][label]["mean"])
    for dom in ("SQL", "Math"):
        assert d["tools"+dom]["seeds"] == SEEDS
        for cell in d["tools"+dom]["results"].values():
            for pop in ("conflict", "two_parsed"):
                s = cell[pop]
                f, l = (np.asarray(s["arms"][a]["D_ok"]["by_seed"]) for a in ("first", "last"))
                audit.close(s["priority"]["D_ok"]["by_seed"], (f-l)/2)
        for cell in d["single"+dom]["results"].values():
            assert cell["seeds"] == SEEDS
            a, b, c = (np.asarray(cell["arms"][k]["D"]["by_seed"]) for k in ("logged", "mirror", "redraw"))
            audit.close(cell["effects"]["D"]["by_seed"], (a-b)/2)
            audit.close(cell["effects"]["reduction"]["by_seed"], abs(a)-abs(c))
    for cell in d["modes"]["results"].values():
        x = cell["populations"]["conflict"]["estimates"]
        audit.close(x["position"]["mean"], (x["first.D"]["mean"]-x["last.D"]["mean"])/2)
        r = cell["routes"]
        for arm in ("q_mode", "base", "direct", "direct_base", "direct_other"):
            audit.close(r["switch_minus_"+arm]["mean"], r["switch_mode"]["mean"]-r[arm]["mean"])


def forecasts(d, w):
    # Put the equal-accuracy pair first, then the other new pairs by solver gap.
    for task, partner in (("spider","qwen3"), ("bird","qwen3"), ("spider","o37"), ("bird","o37"),
                          ("kaggle",None), ("wiki",None)):
        for model in w.PAIR:
            if partner:
                x = d["forecasts"]["cells"]["/".join([task,partner,model])]
                f = x["routes"]["fixed"]
                label = w.SQL[task], "Gemma / "+w.MODEL[partner]
            else:
                x = d["fresh"]["cells"][task+"/"+model]
                f = x["forecast"]
                label = NEW[task], "Qwen / OLMo"
            yield (*label, model, x["comparisons"]["conflict"], f)


def figure(d, w):
    """Aligned rows show a conditional effect and a separate full-sample estimand."""
    fig = w.plt.figure(figsize=(7.25, 3.10))
    p = w.PALETTE
    text = p["text"]
    axes = [fig.add_axes([x, .109, width, .749]) for x, width in
            [(0, .358), (.376, .255), (.677, .303)]]
    names, left, right = axes
    names.set_xlim(0,1)
    names.axis("off")
    for ax in axes:
        ax.set_ylim(5.5,-.5)
        ax.axhspan(3.5,5.5,color="#edf4f7",lw=0,zorder=-4)
        for i in range(5):
            ax.axhline(i+.5, color=p["line"] if i==3 else p["grey"], lw=1.1 if i==3 else .62,zorder=-3)
    for ax, xlim, ticks, title in (
            (left, (-1,58), [0, 20, 40], "Effect on conflicts (pp)"),
            (right, (-4,20), [0, 5, 10, 15, 20], "Full benchmark H (pp)")):
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_yticks([])
        ax.tick_params(length=0, labelsize=8, colors=text, pad=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for t in ticks:
            ax.axvline(t,color=p["hint"] if t==0 else "#d5dfe5",lw=.65,zorder=-2)
        ax.set_title(title, pad=5, fontsize=9.1, color=text, weight="bold")
    names.text(.01,1.035,"Test",transform=names.transAxes,color=text,fontsize=9.1,weight="bold")
    names.text(.454,1.035,"Solver pair",transform=names.transAxes,color=text,fontsize=9.1,weight="bold")
    for i,(task,pair,model,v,f) in enumerate(forecasts(d,w)):
        y = i//2
        if not i%2:
            names.text(.01,y,task,va="center",color=text,fontsize=8.35)
            names.text(.454,y,pair,va="center",color=text,fontsize=8.1)
        color, symbol, shift = (p["cool"],"o",-.178) if model=="o37" else (p["warm"],"s",.178)
        for ax,stat in [(left,v["D"]),(right,f["observed"]["H"])]:
            lo,hi=stat["interval"]
            ax.plot([lo,hi],[y+shift]*2,lw=1.45,color=color,solid_capstyle="round")
            ax.plot(stat["mean"],y+shift,symbol,color=color,ms=4.4,markeredgewidth=.3)
        right.plot(f["predictions"]["gap"],y+shift,marker="|",ms=7.3,mew=2.8,color="white",zorder=4)
        right.plot(f["predictions"]["gap"],y+shift,marker="|",ms=7.0,mew=1.35,color=text,zorder=5)
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],color=p[c],lw=1.45,marker=s,ms=4.5,label=m+" student")
             for c,s,m in (("cool","o","OLMo"),("warm","s","Qwen"))]
    handles.append(Line2D([],[],ls="",marker="|",ms=7,mew=1.35,color=text,label="Forecast fixed before evaluation"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.50,1.013),ncol=3,fontsize=8.35,
               frameon=False,labelcolor=text,handletextpad=.5,columnspacing=2)
    w.save(fig,"predictions")
    w.plt.close(fig)


def tables(d,w):
    val,ci,pt=w.value,w.with_ci,w.point
    def pct(row,*keys):
        return [val(row[k]["mean"]) for k in keys]
    table=[]
    for task,pair,m,v,f in forecasts(d,w):
        table.append([task,pair,w.MODEL[m],v["n"],ci(v["D"]),val(f["predictions"]["copy"],2),
                      val(f["predictions"]["gap"],2),ci(f["observed"]["H"])])
    w.tex("prospective",table)
    fresh=[]
    for env,title in NEW.items():
        for m in w.PAIR:
            x=d["fresh"]["cells"][env+"/"+m]
            f=x["comparisons"]["conflict"]
            fresh.append([title,w.MODEL[m],pt(f["D_first"]),pt(f["D_last"]),pt(x["comparisons"]["executable"]["D"]),
                          *[val(x["arms"][k]["all"]["average"]["mean"]) for k in ("base","first","last","equal")],
                          ci(x["equal_gains"]["weaker_order"])])
    w.tex("fresh",fresh)
    transfer,whole,practice,impact=[],[],[],[]
    for dom,envs in (("SQL",w.SQL),("Math",w.MATH)):
        for env,title in TOOLS.items():
            for m in w.PAIR:
                x=d["tools"+dom]["results"][env+"/"+m]
                a,b=x["conflict"],x["two_parsed"]
                lead=[dom,title,w.MODEL[m]]
                transfer.append([*lead,a["n"],*[pt(a["arms"][k]["D_ok"]) for k in ("first","last")],
                                 ci(a["priority"]["D_ok"]),b["n"],pt(b["priority"]["D_ok"]),
                                 pt(a["priority"]["D_name"])])
                if env in ("api","bfcl"):
                    a=x["all"]["arms"]
                    whole.append([*lead,*[val(a[k]["A_ok"]["mean"]) for k in ("base","first","last","equal")],
                                  *[val(a[k]["U_ok"]["mean"]) for k in ("base","first","last","equal")]])
        for env,title in {**envs, **(w.MATH if dom=="SQL" else w.SQL)}.items():
            for m in w.PAIR:
                x=d["single"+dom]["results"][env+"/"+m]
                prefix=[dom,title,w.MODEL[m]]
                arms=x["arms"]
                practice.append([*prefix,*[pt(arms[k]["D"]) for k in ("logged","mirror","redraw")],
                                 ci(x["effects"]["D"]),ci(x["effects"]["reduction"])])
                if env in envs:
                    r=x["redraw_minus_logged"]
                    impact.append([title,w.MODEL[m],*[val(arms[k]["whole"]["mean"]["mean"]) for k in ("logged","redraw")],
                                   *[ci(r[k]) for k in ("mean","minimum","both")]])
    for name,rows in (("calls",transfer),("callmean",whole),("shuffle",practice),("benefit",impact)):
        w.tex(name,rows)
    main = [r for r in practice if (r[1] in w.SQL.values()) == (r[0]=="SQL")]
    assert [r[1:3] for r in main] == [r[:2] for r in impact]
    w.tex("collector", [r[1:6]+[r[-1], j[-1], j[-3]] for r,j in zip(main,impact,strict=True)])
    w.tex("derivations", [r[1:3]+r[4:7] for r in transfer if r[0]=="Math" and r[1] in ("API-Bank","BFCL")])
    modes,routes=[],[]
    for env,title in w.SQL.items():
        for m in w.PAIR:
            x=d["modes"]["results"][env+"/"+m]
            r=x["routes"]
            p=x["populations"]
            c=p["conflict"]["estimates"]
            label=[title,w.MODEL[m]]
            modes.append([*label,pt(c["first.D"]),pt(c["last.D"]),ci(c["position"]),
                          pt(p["all"]["estimates"]["change.copy"]),
                          *[ci(p[pop]["estimates"]["change.accuracy"]) for pop in ("neither","usable")]])
            routes.append([*label,p["invalid"]["n"],*pct(r,"q_mode","other","base","direct","direct_base",
                            "direct_other","switch_mode"),ci(r["switch_minus_q_mode"])])
    w.tex("modes",modes)
    w.tex("routes",routes)
