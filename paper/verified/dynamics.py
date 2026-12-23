"""Check the matched quantities in the two crossed experiments and create graphics and tables."""
import numpy as np
FIRST=["gr8","phi14","olmo13"]
MOMENTS="seven"
RESTART="seven"
def cohort(tag,all_models):
    return FIRST if tag=="three" else all_models
def tables(api):
    result,table,row,entry,show,number=[api[k] for k in ("result","table","row","entry","show","number")]
    labels=api["LABEL"];models=api["MODELS"];z=result("1106/seven")
    def field_entry(data,k,field,i=None):return entry(data[k],field,i)
    def modelrows(sample,fn):
        return [row(labels[models.index(m)],*fn(i)) for i,m in enumerate(sample)]+[r"\midrule",row("Mean",*fn(None))]
    def metric(d,arm,key,i=None):
        val=d[arm]["levels"][key]
        return val["mean"] if i is None else val["by_fit"][i]
    def check(x,y):
        assert np.allclose(x,y,rtol=0,atol=.00003),(x,y)
    res=result("1119/"+MOMENTS);w=res["report"];sample=res["students"]
    assert sample==cohort(MOMENTS,models)
    for k in ("copy_X","valid","pixel_X","pixel_M","pixel_all","other_pixel_X"):
        for arm,ref in (("AA","Min"),("OO","One")):
            check(w[arm]["levels"][k]["by_fit"],[metric(z["report"],ref,"primary" if k=="copy_X" else k,models.index(m)) for m in sample])
        for i in range(len(sample)):
            a,b,c,d=[metric(w,name,k,i) for name in ("AA","AO","OA","OO")]
            check(metric(w,"optimizer",k,i),.5*(b-a+d-c))
            check(metric(w,"weights",k,i),.5*(c-a+d-b))
    for key,field in (("statecopy","copy_X"),("stateeight","pixel_all")):
        table(key,modelrows(sample,lambda i:[field_entry(w,name,field,i) for name in ("A","O","AA","AO","OA","OO")]+
            [number(metric(w,name,field,i)) for name in ("optimizer","weights")]))
    rows=[]
    for m in sample:
        info=res["checks"][m]
        for j,code in enumerate(("AA","AO","OA","OO")):
            if not j and rows:rows.append(r"\midrule")
            arr=info["trajectory"][code]["X"]
            assert len(arr)==5
            check(arr[0],info["trajectory"][code[0]+code[0]]["X"][0])
            rows.append(row(labels[models.index(m)] if not j else "",code,
                        *(show(x,2) for x in arr)))
    table("trajectory",rows)
    resume=result("1122/"+RESTART)
    assert resume["students"]==cohort(RESTART,models)
    d=resume["report"]
    for arm,ref in (("AContinue","Min"),("OContinue","One")):
        check(d[arm]["levels"]["pixel_all"]["by_fit"],
              [metric(z["report"],ref,"pixel_all",models.index(m)) for m in resume["students"]])
    table("restart",modelrows(resume["students"],lambda i:
        [number(-metric(d,a,"copy_X",i)) for a in ("Continue","Resume","Omit")]+
        [number(metric(d,a,"pixel_all",i)) for a in ("Continue","Resume","Omit")]))
    x=result("1118/seven")
    assert x["students"]==models
    m=x["report"]
    for k in ("Min","One"):
        check(m["before_"+k]["levels"]["pixel_all"]["by_fit"],z["report"][k]["levels"]["pixel_all"]["by_fit"])
    for i in range(7):
        a,b,c,d=[metric(m,key,"pixel_all",i) for key in ("Min_Min","Min_One","One_Min","One_One")]
        check(metric(m,"One-Min_log","pixel_all",i),(b-a+d-c)/2)
        check(metric(m,"One-Min_weights","pixel_all",i),(c-a+d-b)/2)
        check(metric(m,"One-Min_interaction","pixel_all",i),d-c-b+a)
    table("second",modelrows(models,lambda i:
          [field_entry(m,k,"pixel_all",i) for k in ("before_Min","before_One","Min_Min","Min_One","One_Min","One_One")]+
          [number(metric(m,"One-Min_"+name,"pixel_all",i)) for name in ("log","weights","total")]))
    table("continue", [row(name,*(field_entry(m,k,field) for field in ("copy_X","pixel_M","pixel_X","valid","pixel_all","pixel_all16")))
          for name,k in (("AA","Min_Min"),("AO","Min_One"),("OA","One_Min"),("OO","One_One"))])
    z=result("1109/three")
    assert z["students"]==FIRST and z["times"]==[4,18,35,60]
    rows=[]
    for k in ("copy_X","pixel_all"):
        if rows:rows.append(r"\midrule")
        rows.append(r"\multicolumn{6}{@{}l}{\emph{"+("Reduction in copying" if k=="copy_X" else "Gain on all eight")+r"}}\\")
        for learner in FIRST+[None]:
            r=z["results"][learner]["metrics"][k] if learner else z["summary"][k]["overall"]
            check(r["effect"],r["step"][1]-r["step"][3])
            rows.append(row(labels[models.index(learner)] if learner else "Mean",
               *(show(a,1) for a in r["step"]),show(r["effect"],1)))
    table("rotate",rows)
    rows=[]
    for learner in FIRST:
        r=z["results"][learner]
        for i in range(4):
            if i==0 and rows:rows.append(r"\midrule")
            cells=[]
            for k in ("copy_X","pixel_all"):
                cells.extend([show(r["rows"]["R"+str(i)][0]["metrics"][k],1),
                              *(show(x,1) for x in r["metrics"][k]["matrix"][i])])
            rows.append(row(labels[models.index(learner)] if i==0 else "","R"+str(i),*cells))
    table("rotations",rows)

def graphics(api,plt,save):
    from matplotlib.patches import Rectangle
    result,show,ink,mid,grid,teal=[api[k] for k in ("result","show","INK","MID","GRID","TEAL")]
    w=result("1119/"+MOMENTS)["report"];d=result("1118/seven")["report"]
    def scores(tab,codes):
        return np.array([tab[k]["levels"]["pixel_all"]["mean"] for k in codes]).reshape(2,2)
    panels=[("1   Resume from step 18","Source of AdamW state",scores(w,["AA","AO","OA","OO"])),
           ("2   Train on the next log","Source of verified calls",scores(d,["Min_Min","Min_One","One_Min","One_One"]))]
    fig=plt.figure(figsize=(6.45,1.69))
    ax=fig.add_axes([0,0,1,1],frameon=False)
    ax.set(xlim=(0,645),ylim=(0,169));ax.axis("off")
    def label(x,y,text,size=8.6,col=ink,bold=False,center=True):
        ax.text(x,y,text,ha="center" if center else "left",va="center",color=col,
                fontsize=size,fontweight="bold" if bold else "normal")
    for i,(title,top,a) in enumerate(panels):
        x=331*i
        label(x+158,155,title,10.2,ink,True)
        label(x+161,129,top,8.9,mid)
        ax.plot([x+91,x+231],[120,120],color=grid,lw=.7)
        for j,lab in enumerate(("Agree","One")):label(x+126+70*j,107,lab,8.65,ink,True)
        label(x+43,107,"Weights",8.65,ink,True)
        label(x+273,107,"Change",8.65,ink,True)
        for j,lab in enumerate(("Agree","One")):
            y=73-42*j
            label(x+43,y,lab,8.9)
            for h,val in enumerate(a[j]):
                x0=x+92+70*h
                ax.add_patch(Rectangle((x0,y-18.5),68,37,facecolor="#edf2f2" if j==h else "#ffffff",
                          edgecolor="#abbfc4",lw=.62))
                label(x0+34,y,show(val,1)+"%",9.5,ink,j==h)
            delta=a[j,1]-a[j,0]
            label(x+273,y,("+" if delta>=0 else "−")+show(abs(delta),1),9.6,teal if delta>=0 else api["WARM"],True)
    ax.plot([322.5,322.5],[10,163],color=grid,lw=.72)
    save(fig,"twoexchanges")
