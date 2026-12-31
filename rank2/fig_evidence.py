"""Side-by-side question panels with common units. Only published aggregates."""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rank2 import fig_calibration as nq

SOURCE=nq.SOURCE
STEPS=("max/q","max/b","max/e","learned","full/q","full/b","full/e")
ROWS=("Question","Shuffled passage","Intact passage","No verdicts","Question","Shuffled passage","Intact passage")
POSITIONS=[7,6,5,3,2,1,0]


def read(name):
    return json.loads((SOURCE/(name+".json")).read_bytes())


def estimates():
    verified=read("check_span_calibrate")
    assert verified["pass"] and verified["checked"]==1960
    for k in ("span_assessment.json","span_calibrate.json"):
        assert verified["files"][k]==hashlib.sha256((SOURCE/k).read_bytes()).hexdigest()
    span=read("span_calibrate")["panels"]["full"]["em"]
    direct=read("span_assessment")["panels"]["full"]["em"]["all"]
    result={}
    for key,source,before,after,change in [("nq",nq.load(),"four","all","change"),("span",span,"4","10","delta")]:
        values=[]
        for step in STEPS:
            u,v,z=[source[at+"/"+step] for at in (before,after,change)]
            assert abs(v["point"]-u["point"]-z["point"])<1.e-8
            if step.startswith("max/") and key=="span":
                arm=step[-1]
                for target,item in [("4/"+arm,u),("10/"+arm,v),("d"+arm,z)]:
                    for field in ("point","lower","upper"):
                        assert abs(item[field]-direct[target][field])<1.e-8
            values.append([u["point"],v["point"],z["point"],z["lower"],z["upper"]])
        result[key]=np.array(values)
    return result


def figure(folder):
    vals=estimates()
    ink,muted,edge="#173145","#506472","#dce4e8"
    colors=["#8c412d","#695792","#006759","#506472"]*2
    bg="#e5f5ee"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42})
    f=plt.figure(figsize=(7.02,3.11))
    for panel,(key,x0,title) in enumerate((("nq",.218,"Natural Questions   4 → 31"),
                                            ("span",.622,"SQuAD   4 → 10"))):
        a=f.add_axes([x0,.165,.280,.714])
        a.set_xlim(-15.5,10.4)
        a.set_ylim(-.58,8.55)
        for edge_name,spine in a.spines.items():
            spine.set_visible(False)
        a.set_xticks(np.arange(-15,11,5))
        a.set_yticks([])
        a.tick_params(length=0,labelsize=7.6,pad=4,colors=muted)
        a.grid(axis="x",color=edge,lw=.63,zorder=-2)
        a.axvline(0,color=muted,lw=.84)
        f.text(x0,.925,title,color=ink,weight="bold",size=8.7)
        a.text(0,1.002,"Effect of expansion",transform=a.transAxes,ha="left",color=muted,size=7.5)
        a.text(1.26,1.002,"Points",transform=a.transAxes,ha="right",color=muted,size=7.5)
        for j,(y,z) in enumerate(zip(POSITIONS,vals[key])):
            u,v,x,lo,hi=z
            c=colors[j]
            if j in (2,6):
                a.axhspan(y-.42,y+.42,xmin=0,xmax=1.286,clip_on=False,color=bg,zorder=-3)
            a.plot([lo,hi],[y,y],color=c,lw=1.45,solid_capstyle="round",zorder=2)
            a.plot(x,y,"o",color=c,markersize=4.4 if j in (2,6) else 3.8,zorder=3)
            a.text(1.26,y,f"{x:+.2f}".replace("-","−"),transform=a.get_yaxis_transform(),
                   va="center",ha="right",color=c,weight="bold" if j in (2,6) else "normal",size=8.)
            if not panel:
                a.text(-.727,y,ROWS[j],transform=a.get_yaxis_transform(),ha="left",va="center",
                       size=8.,color=c,weight="bold" if j in (2,6) else "normal")
        if not panel:
            for y,label in [(8.14,"Raw judge"),(4.11,"Calibrated selector")]:
                a.text(-.754,y,label,va="center",ha="left",color=ink,size=8.4,weight="bold",
                       transform=a.get_yaxis_transform())
    f.text(.57,.010,"Change in acceptance (percentage points)",size=8.,color=muted,ha="center")
    folder.mkdir(parents=True,exist_ok=True)
    f.savefig(folder/"evidence.pdf",metadata={"CreationDate":None,"ModDate":None})
    f.savefig(folder/"evidence.png",dpi=208)
    plt.close(f)
    print("PASS",sum(z.size for z in vals.values()),"cells")


if __name__=="__main__":
    figure(Path(os.environ["RANK_PRIVATE"]))
