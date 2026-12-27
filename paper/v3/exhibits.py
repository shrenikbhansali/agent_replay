"""Produce tables, vector plots and a source/output manifest from aggregate reports."""
from pathlib import Path
import hashlib, json, sys
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size":9,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
repo=Path("../..")
tracked={}
def get(p):
    data=p.read_bytes()
    tracked[str(p)]=hashlib.sha256(data).hexdigest()
    return data
def card(folder,key="summary"):
    path=repo/"results/oral"/folder/(key+".json")
    data=get(path)
    ck=json.loads(get(path.with_name(path.name.replace("summary","checked"))))
    assert ck["verified"] and ck["summary_sha256"]==tracked[str(path)]
    return json.loads(data)
a=card("e81_bird_sameslot","summary_ms24")
def py(name):return card("e82_lcb_upgrade","summary_"+name)
b=py("in_domain_sealed_target")
dev=py("in_domain_dev")
ood=py("ood_bird_sealed_target")
def tab(name):return card("e91_tabmwp_v2","summary_"+name)
t=tab("v2_phi14_gr8_sealed_test")
to=tab("ood_bird_ms24_gemma412_sealed_test")
tab("v2_phi14_gr8_dev")
public=card("e16_genselect_perm")
h4=card("e15_zephyr_h4_dpo")
p=card("e1321_p4_bounds")
scale=card("e5_scale_mechanism")
for d in ["e12_dataset_audit","e12b_genselect_audit","e23_c2","e23b_c2_pure","e7_unified_mechanism"]:card(d)
card("e21_t2","summary_math_dev")
for key in ["1219/all","1220/all","1238/all","1223/triple"]:
    get(repo/"results/program"/(key+".json"))
get(repo/"prereg/e15_zephyr_h4_dpo.yaml")
derived=json.loads(get(Path("derived.json")))
names={"o37":"OLMo","qwen3":"Qwen"}
labels={"first":"First","last":"Last","base":"Base","logged":"Logged","redraw":"Redraw","equal":"Equal","m1_redraw":"Redraw","m2_redraw_mix":"Mix","m4b_veraux_tag":"Tags","logged_mix":"Logged + mix"}
tables={}
def row(table,*args):
    tables.setdefault(table,[]).append(" & ".join(map(str,args))+r" \\")
def rule(*ts):
    for table in ts:tables.setdefault(table,[]).append(r"\midrule")
def num(x,n=2):return "$"+f"{x:.{n}f}"+"$"
def ci(x,n=2):
    y=[x["point"],*x["ci95"]] if isinstance(x,dict) else x
    return "$"+f"{y[0]:.{n}f}\\,[{y[1]:.{n}f},{y[2]:.{n}f}]$"
def point(x):return x["point"] if isinstance(x,dict) else x
def nums(xs):return [num(point(y)) for y in xs]
for line in get(Path("../v2/tables/priority.tex")).decode().splitlines():
    k=[s.strip() for s in line.split("&")]
    if (k[0],k[1]) in [("SQL","Spider"),("Math","GSM8K"),("Math","SVAMP"),("SQL","BIRD")]:
        tables.setdefault("origins",[]).append(" & ".join(k[1:]))
interactions=[]
for domain,panels in [("sql",a["k2_same_slot"]),("python",b["readers"])]:
    lab="BIRD" if domain=="sql" else "Python"
    if domain=="python":rule("upgrades","split","stability","absolute")
    for m,rn in names.items():
        z=panels[m]
        u=z["arms"]
        v=derived[domain][m]
        primary=z.get("primary_I",z.get("primary_upgrade_interaction"))
        result=primary["I_full_workload_pp"]
        gains=[u[arm][f"G_slot{j}_pp"]["point"] for arm in ("first","last") for j in (1,2)]
        f1,f2,l1,l2=gains
        fav,dis=(f1+l2)/2,(f2+l1)/2
        assert abs(fav-dis-result["point"])<1e-8
        for k,(x1,x2,y1,y2) in enumerate(v["cells"]):
            assert max(abs(y1-x1-gains[2*k]),abs(y2-x2-gains[2*k+1]))<1e-7
        assert abs(sum(v[s][0] for s in ["gain","loss","same"])-result["point"])<1e-8
        row("upgrades",lab,rn,*nums(gains),num(fav),num(dis),ci(result))
        row("stability",lab,rn,*nums(result["per_seed"]+result["loco_range"]+result["loso_range"]))
        row("split",lab,rn,*[ci(v[s]) for s in ("gain","loss","same")])
        interactions.append((lab,rn,result,v))
        ops = a["k4_same_slot"][m]["arms"] if domain=="sql" else u
        col = "slot0_minus_slot3_gain_pp" if domain=="sql" else "G_slot1_minus_slot2_pp"
        redraw = "m1_redraw" if domain=="sql" else "redraw"
        row("gaps",lab,rn,ci(ops["logged"][col]),ci(ops[redraw][col]),ci(v["gap_reduction"]))
        for arm in ("base","first","last","equal","logged","redraw"):
            if arm not in u:continue
            k=u[arm]
            cell=[k[f"{mode}_s{j}_pct"] for mode in ("orig","upg") for j in (1,2)]
            row("absolute",lab,rn,labels[arm],*nums(cell),num(k["unaided_pct"]),ci(k["G_slot1_minus_slot2_pp"]))
            if domain=="python":
                row("copies",rn,labels[arm],*[num(y,1) for y in v["copy"][arm]],num(v[arm][4]),num(sum(k["syntax_invalid_pct"][j] for j in ("upg_s1","upg_s2"))/2))
        if domain=="python":
            row("parts",rn,ci(v["correct_copy"]),ci(v["correct_other"]),ci(v["redraw_vs_logged"]))
for m,rn in names.items():
    z=a["k4_same_slot"][m]
    for ak in ("base","logged","m1_redraw","m2_redraw_mix","m4b_veraux_tag"):
        k=z["arms"][ak]
        row("slots",rn,labels[ak],*nums([k["same_slot_by_j"][f"slot{j}"]["G_pp"] for j in range(4)]),ci(k["slot0_minus_slot3_gain_pp"]),num(k["rand_perm_upg_pct"]),num(k["unaided_pct"]))
    for ak in ("m1_redraw","m2_redraw_mix","m4b_veraux_tag"):
        k=z["contrasts_vs_logged"][ak+"_minus_logged"]
        row("schedule",rn,labels[ak],*[ci(k["arrival_upg_"+key+"_pp"]) for key in ("delta_A","true_delta_F","delta_R")])
    x=public["readers"][m]["direct"]
    for key,n in [("base_direct","Base"),("orig_direct","Original"),("redraw_direct","Redraw")]:
        k=x["arms"][key]
        row("gen",rn,n,*nums([k[s] for s in ("orig_sel_acc_pct","wf_sel_acc_pct","wl_sel_acc_pct","mean_wf_wl_sel_pct","malformed_orig_pct")]),ci(k["D_pos_sel_pp"]))
    z=x["orig_vs_redraw"]
    row("genchange",rn,*[ci(z[k]) for k in ("D_pos_sel_orig_minus_redraw_pp","wl_sel_redraw_minus_orig_pp","mean_sel_redraw_minus_orig_pp")])
    for reg in ("real","cap"):
        for ak in ("logged","m1_redraw","logged_mix","m2_redraw_mix","m4b_veraux_tag"):
            k=t["by_model"][m]["arms"][ak+"_"+reg]
            row("factor",rn,"Full" if reg=="real" else "Cap",labels[ak],*nums([k["deployment"][s] for s in ("A","F","R")]),num(k["unaided_acc_pct"]),ci(k["conflict_D_pos_pp"]))
    for key,n in [("no_switch_first","First"),("switch_to_last","Last"),("switch_to_redraw","Equal")]:
        k=p["continual_rule_reversal"][m]["mixed"][key]
        row("switch",rn,n,*nums([k["after_"+view]["acc_pct"] for view in ("b1_unseen_test","b2_prev_b1","b2_new_b2","b2_unseen_test")]),ci(k["after_b2_unseen_test"]["D_pos_pp"],1))
    for key,n in [("pos_only","Position"),("src_only","Tag"),("aligned","Aligned"),("opposed","Opposed")]:
        k=p["counterbalanced_pos_x_src"][m][key]
        row("cues",rn,n,ci(k["D_pos_pp"],1),ci(k["D_src_Alpha_minus_Beta_pp"],1),*[num(y,1) for y in k["cells_acc_pct"].values()])
for lab,src,arms in [("SQL",a["k4_same_slot"],("logged","m1_redraw")),("Code",b["readers"],("logged","redraw")),("Math",t["by_model"],("logged_cap","m1_redraw_cap"))]:
    if lab!="SQL":rule("policy")
    for m,rn in names.items():
        k=src[m]["arms"]
        def trio(arm):
            if lab=="Math":return [point(k[arm]["deployment"][c]) for c in "AFR"]
            pref="arrival_upg_" if lab=="SQL" else "upg_"
            return [k[arm][pref+c+"_pct"] for c in "AFR"]
        unaid=k[arms[1]]["unaided_acc_pct" if lab=="Math" else "unaided_pct"]
        row("policy",lab,rn,num(trio("base")[0]),*nums(trio(arms[0])+trio(arms[1])),num(unaid))
for k,n in [("h4_released","Released"),("h4_random","Random"),("h4_tie_aware","Symmetric"),("h4_reversed","Reversed")]:
    z=h4["arms"][k]
    row("preference",n,*[num(z[c],4 if c=="t270_mean_margin" else 2) for c in ["t270_sum_margin","t270_mean_margin","t270_win_pct","strict1728_acc_pct"]])
readers=dict(names,qwen25_7b="Qwen2.5 7B",qwen25_14b="Qwen2.5 14B",qwen25_32b="Qwen2.5 32B",llama31_8b="Llama 3.1 8B",olmo13="OLMo 2 13B",gr8="Granite 3.3 8B",phi14="Phi-4 14B")
for z in scale["scale_ladder"]:
    row("scale",readers[z["model"]],num(z["base_acc_pct"]),num(z["trained_acc_pct"]),*nums([z[s] for s in ("D_first_pp","D_last_pp")]),ci(z["Delta_pos_pp"]))
# Forecast tables show every scalar point & range, including misses.
def record(dataset,label,r,actual):
    lo,hi=r["interval"]
    value=num(actual)
    if not lo<=actual<=hi:value=r"\textbf{"+f"{actual:.2f}"+"}"
    return [num(r["point"],1),f"$[{lo:g},{hi:g}]$",value]
for bench,spec in [("Code","e82_lcb_upgrade_lockbox"),("Math","wave9_lockbox_predictions")]:
    lock=yaml.safe_load(get(repo/"prereg"/(spec+".yaml")))["predictions"]
    for transfer,q in enumerate(lock.values()):
        family="SQL transfer" if transfer else "In domain"
        output={}
        q=q.get("unconditional_prior_predictions",q)
        for key,group in q.items():
            for k,r in group.items():
                m=k.split("_")[0]
                if bench=="Math":
                    z=(to if transfer else t)["by_model"][m]
                    u=z["arms"]
                    c=z["paired_contrasts"]
                    s=c["first_stress_minus_last_stress"]
                    if "Delta_pos" in key:lab,y=r"$\Delta$",s["Delta_pos_conflict_pp"]
                    elif "H_deploy" in key:lab,y="$H$",s["H_deploy_gap_pp"]
                    elif "equal" in key:lab,y="Equal $D$",u["equal_stress"]["conflict_D_pos_pp"]
                    elif "logged_D" in key:lab,y="Logged $D$ (cap)",u["logged_cap"]["conflict_D_pos_pp"]
                    elif "m1_minus" in k:lab,y="Redraw $-$ Logged, $A$ (cap)",c["m1_redraw_cap_minus_logged_cap"]["delta_A_pp"]
                    elif "m4b_veraux" in k:lab,y="Tags $-$ Redraw, $A$ (cap)",c["m4b_veraux_tag_cap_minus_logged_cap"]["delta_A_pp"]["point"]-c["m1_redraw_cap_minus_logged_cap"]["delta_A_pp"]["point"]
                    elif "unaided" in k:lab,y="Mix $-$ Logged, unaided",c["m2_redraw_mix_real_minus_logged_real"]["delta_unaided_pp"]
                    else:lab,y="Tags $D$ (full)",u["m4b_veraux_tag_real"]["conflict_D_pos_pp"]
                else:
                    z=(ood if transfer else b)["readers"][m]
                    if key in ("I_full_workload_pp","orig_conflict_Delta_pp"):
                        lab="$I$" if key.startswith("I_") else r"$\Delta$ (original)"
                        y=z["primary_upgrade_interaction"][key]
                    elif "slot2_redraw" in key:lab,y="Redraw $-$ Logged, $G_2$",z["practical_redraw_vs_logged"]["G_slot2_redraw_minus_logged_pp"]
                    else:
                        arm=next(x for x in ["equal","logged","redraw"] if x in key)
                        lab,y=labels[arm]+" $G_1-G_2$",z["arms"][arm]["G_slot1_minus_slot2_pp"]
                output.setdefault(lab,{})[m]=record(bench,lab,r,point(y))
        assert sum(len(d) for d in output.values())==(4 if transfer else 12)
        if tables.get("forecast"):rule("forecast")
        for label,x in output.items():
            row("forecast",bench,family,label,*x.get("o37",["--"]*3),*x.get("qwen3",["--"]*3))
for k, rows in tables.items():
    path=Path("tables",k+".tex")
    content="\n".join(rows)+"\n"
    if "--check" in sys.argv:assert path.read_text()==content, k
    else:path.write_text(content)
    get(path)

blue,red,dark,grey="#006C79","#BB4827","#182942","#516178"
def save(fig,stem):
    fig.savefig("figures/"+stem+".pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
if "--check" not in sys.argv:
    v=b["readers"]["o37"]["arms"]
    fig,ax=plt.subplots(figsize=(3.26,1.94))
    fig.subplots_adjust(left=.03,right=.97,bottom=.17,top=.80)
    ax.set(xlim=(-.61,1.60),ylim=(-.45,6.9))
    ax.set_axis_off()
    for y in [0,2,4,6]:
        ax.plot([0,1],[y,y],color="#dfe4e7",lw=.8,zorder=0)
    ax.text(-.6,7.65,"Gain from replacing the solver (pp)",weight="bold",size=9,color=dark)
    for j in [0,1]:
        ax.text(j,-1.2,f"Slot {j+1}",ha="center",va="center",fontsize=9,color=dark)
    for arm,co,sym,ls in [("first",blue,"o","-"),("last",red,"s","--")]:
        ys=[v[arm][f"G_slot{i}_pp"]["point"] for i in (1,2)]
        ax.plot([0,1],ys,ls,color=co,marker=sym,lw=1.9,ms=6,mec="white",mew=.7)
        for j,y in enumerate(ys):
            textpos=j+(-.085 if j==0 else .085)
            ax.text(textpos,y,f"+{y:.2f}",ha="right" if j==0 else "left",color=co,weight="bold",va="center",fontsize=9)
        ax.text(.08,ys[0]+(-1.95 if arm=="first" else 1.88),arm.title(),ha="center",color=co,fontsize=8.6,weight="bold")
    save(fig,"crossover")
    fig,axes=plt.subplots(1,3,figsize=(6.87,1.94),gridspec_kw={"width_ratios":[1.45,1,1.05]})
    fig.subplots_adjust(left=.171,bottom=.173,top=.797,right=.98,wspace=.21)
    for ax,(name,title,color,lim,ticks) in zip(axes,[("gain","New pass",blue,(0,12.8),[0,3,6,9,12]),("loss","New failure",red,(-5,0),[-5,-4,-3,-2,-1,0]),("same","Unchanged",grey,(-1.6,2),[-1,0,1,2])]):
        ax.set(xlim=lim,ylim=(-.52,3.52),xticks=ticks,yticks=[])
        ax.set_title(title+"  (pp)",fontsize=9.2,color=dark,weight="bold",loc="left")
        ax.tick_params(axis="x",length=0,labelsize=8.2,colors=grey)
        ax.grid(axis="x",color="#dfe5ea",lw=.55)
        ax.axvline(0,color=grey,lw=.9)
        for s in ax.spines.values():s.set_visible(False)
        ax.axhline(1.5,color="#c9d2d9",lw=.7)
        for i,(dataset,n,_,v) in enumerate(interactions):
            x,lo,hi=v[name]
            ax.plot([lo,hi],[3-i]*2,color=color,lw=1.65)
            ax.scatter(x,3-i,color=color,marker="o" if i%2==0 else "s",s=34,zorder=4,edgecolor="white",lw=.7)
            if name=="gain":ax.text(-.6,3-i,dataset+"  "+n,color=dark,va="center",ha="right",fontsize=8.55)
    save(fig,"margins")
    fig,ax=plt.subplots(figsize=(3.25,2.13))
    fig.subplots_adjust(left=.12,right=.70,top=.845,bottom=.25)
    ax.set(xlim=(-3,103),ylim=(25.9,34),xticks=[0,25,50,75,100],yticks=[26,28,30,32,34])
    ax.set_title("Final accuracy (%)",fontsize=9.1,fontweight="bold",color=dark,loc="left",pad=7)
    ax.set_xlabel("Replacement shown first (%)",color=dark,fontsize=8.1,labelpad=4)
    ax.tick_params(axis="both",length=0,labelsize=7.8,colors=grey)
    ax.grid(axis="y",color="#dae1e5",lw=.6)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_visible(False)
    arms=b["readers"]["qwen3"]["arms"]
    for arm,color,ls,title,shift in [("base",grey,":","Base",.28),("logged",red,"-","Logged",-.23),("redraw",blue,"--","Redraw",0),("exec",dark,"-.","Fallback",0)]:
        yy=[b["bank_summary"]["exec_public_fallback_upg_pct"]]*2 if arm=="exec" else [arms[arm][s] for s in ("upg_s2_pct","upg_s1_pct")]
        ax.plot([0,100],yy,ls,lw=1.65,color=color)
        ax.text(106,yy[1]+shift,title,ha="left",va="center",color=color,fontsize=8.1,weight="bold")
    save(fig,"schedule")
for n in ["margins","crossover","schedule"]:get(Path("figures",n+".pdf"))
manifest=Path("evidence.json")
if "--check" in sys.argv:
    old=json.loads(manifest.read_text())
    assert old==tracked,[p for p in old if old[p]!=tracked.get(p)]
else:manifest.write_text(json.dumps(tracked,indent=2,sort_keys=True)+"\n")
print(len(tables),"tables and three figures from",len(tracked),"tracked files")
