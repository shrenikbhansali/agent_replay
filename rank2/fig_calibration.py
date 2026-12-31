"""Paired NQ levels and expansion contrasts. No private microdata required."""
import json
import hashlib
from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"rank2/evidence"


def load():
    primary=SOURCE/"bag_assessment.json"
    calibration=json.loads((SOURCE/"nq_calibrate.json").read_bytes())
    assert calibration["pins"][str(primary.relative_to(ROOT))]==hashlib.sha256(primary.read_bytes()).hexdigest()
    k="quasi_exact_match"
    x=calibration["metrics"][k]
    v=json.loads(primary.read_bytes())["metrics"][k]["all"]["estimates"]
    assert calibration["draws"]==16384 and calibration["seed"]==2026123182
    for method in "qbe":
        for key,width in zip("SAD",["four","all","change"]):
            obs=x[width+"/max/"+method]
            ref=v["direct/"+method+"/"+key]
            assert all(abs(obs[k]-ref[k])<1.e-8 for k in ["point","lower","upper"])
    return x


def figure(folder):
    vals=load()
    ink,gray,grid="#142e40","#465c69","#d7e0e4"
    question,scrambled,evidence,plain="#9c3e29","#756598","#006b62","#42608d"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.0,"pdf.fonttype":42})
    f=plt.figure(figsize=(7.08,3.09))
    a=f.add_axes([.211,.128,.334,.754])
    b=f.add_axes([.664,.128,.314,.754])
    for ax in (a,b):
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(-.58,8.18)
        ax.tick_params(axis="both",length=0,labelsize=7.5,pad=4,colors=gray)
        ax.grid(axis="x",color=grid,lw=.54,zorder=-2)
        ax.axhspan(-.54,.54,color="#e4f4ef",zorder=-4)
    a.set_xlim(15,50)
    a.set_xticks([15,25,35,45])
    a.set_xticklabels(["15%","25%","35%","45%"])
    b.set_xlim(-16,10)
    b.set_xticks([-15,-10,-5,0,5,10])
    b.axvline(0,color=gray,lw=.8)
    for pos,title in [(.012,"Verdict input"),(.211,"Acceptance"),(.642,"Change from 4 to 31 (points)")]:
        f.text(pos,.943,title,fontsize=8.6,color=ink,weight="bold")
    for j,(txt,face) in enumerate([("4","white"),("31 answers",ink)]):
        x=.347+j*.058
        a.plot([x],[.955],marker="o",ms=4.4,mfc=face,mec=ink,mew=.95,
               transform=f.transFigure,clip_on=False)
        f.text(x+.014,.955,txt,va="center",color=ink,fontsize=7.55)
    def rowlabel(y,txt,head=False):
        a.text(-.596,y,txt,transform=a.get_yaxis_transform(),fontsize=7.7 if head else 7.65,
               weight="bold" if head else "regular",va="center",color=ink,clip_on=False,
               bbox=dict(fc="white",ec="none",pad=.22))
    rowlabel(7.79,"Highest verdict score",True)
    rowlabel(3.89,"Calibrated with cheap passage cues",True)
    levels=[
        (6.82,"max/q","Question only",question),
        (5.88,"max/b","Shuffled passage",scrambled),
        (4.94,"max/e","Intact passage",evidence),
        (2.86,"learned","No verdict",plain),
        (1.91,"full/q","Question only",question),
        (.96,"full/b","Shuffled passage",scrambled),
        (0.,"full/e","Intact passage",evidence)]
    for y,k,label,tint in levels:
        rowlabel(y,label)
        start,end=[vals[key+"/"+k]["point"] for key in ("four","all")]
        x,lo,hi=[vals["change/"+k][j] for j in ("point","lower","upper")]
        assert lo<x<hi and abs(end-start-x)<1.e-9
        a.plot([start,end],[y,y],lw=1.55,color=tint,zorder=2)
        a.plot(start,y,ms=4.35,marker="o",mew=1.03,mec=tint,mfc="white",zorder=3)
        a.plot(end,y,ms=4.35,marker="o",mew=.8,mec=tint,mfc=tint,zorder=4)
        b.plot([lo,hi],[y,y],color=tint,lw=1.42,solid_capstyle="round",zorder=2)
        b.plot(x,y,ms=4.5,color=tint,marker="o",zorder=3)
        right=x<.5
        b.text(hi+.85 if right else lo-.85,y,f"{x:+.2f}".replace("-","−"),ha="left" if right else "right",
               va="center",fontsize=7.6,color=tint,bbox=dict(fc="white" if y else "#e4f4ef",ec="none",pad=.2))
    folder.mkdir(parents=True,exist_ok=True)
    f.savefig(folder/"calibration.pdf",metadata={"CreationDate":None,"ModDate":None})
    f.savefig(folder/"calibration.png",dpi=184)
    plt.close(f)
    print("PASS",len(levels),"rows")


if __name__=="__main__":
    figure(Path(os.environ["RANK_PRIVATE"]))
