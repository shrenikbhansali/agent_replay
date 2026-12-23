"""Check every three-factor marginal, then draw a row for each test presentation."""
import numpy as np
from itertools import product
PANELS=(("five","Named"),("seven","Named"))
ARMS=("E","O","A")
ORDER=("FF","FR","RF","RR")
CLIENT=("AA","AB","BA","BB")
def validate(api,tag,role):
    z=api["result"]("1138/"+tag)
    lock=api["result"]("1138/locked")["plans"][role]
    starts=api["result"]("1120/locked")["candidates"]["o332"][role]
    n=64 if role=="Named" else 46
    assert z["role"]==role and len(lock["groups"])==lock["complete"]==n
    assert starts["all_edits"]==lock["eligible"]
    assert len({g[0]//4 for g in lock["groups"]})==n
    for g in lock["groups"]:assert g==list(range(4*(g[0]//4),4*(g[0]//4)+4))
    for arm in ARMS:
        for key,row in enumerate(lock["choices"][arm]):
            block=np.zeros((2,2,2,2),int)
            for c,p,r,s in product(range(2),repeat=4):
                block[c,p,r,s]=int(r^s==row[2*c+p])
            assert block.sum()==8
            assert all(np.all(block.sum(axis=j)==1) for j in range(4))
            if arm!="A":assert block[0,0,0,0]==int(arm=="E")
        if arm=="A":assert all(t==n//2 for t in lock["counts"][arm])
        for m,x in z["checks"].items():
            assert x["arms"][arm]["changes"]==2*n
            cost=x["common"]["cost"]
            assert cost["n"]==16*n and cost["steps"]==n and cost["mass"]==cost["nonzero"]==8*n
    panel=z["report"]
    even=np.array([0,1,1,0])[:,None]==np.array([0,1,1,0])[None,:]
    for metric in ("pixel","other_pixel","valid"):
        for a in ARMS:
            vals=panel[a]["levels"]
            y=np.array([[vals[metric+"_"+o+k]["mean"] for k in CLIENT] for o in ORDER])
            for suffix,mask in (("even",even),("odd",~even)):
                assert np.isclose(np.mean(y[mask]),vals[metric+"_"+suffix]["mean"],atol=.00002)
        def vec(a,key):return np.asarray(panel[a]["levels"][metric+"_"+key]["by_fit"])
        d=(vec("E","even")-vec("O","even")+vec("O","odd")-vec("E","odd"))*.5
        assert np.allclose(d,panel["interaction"]["levels"][metric]["by_fit"],atol=.00002)
    return z
def tables(api):
    table,row,entry,show=[api[k] for k in ("table","row","entry","show")]
    labels=dict(zip(api["MODELS"],api["LABEL"],strict=True))
    totals=[];students=[];cis=[]
    for tag,role in PANELS:
        record=validate(api,tag,role);panel=record["report"]
        label=role+" ("+str(len(record["students"]))+")"
        for a in ARMS:
            totals.append(row(label,a,*(entry(panel[a],f,n=2) for f in
             ("pixel_even","pixel_odd","other_pixel_even","other_pixel_odd","pixel","valid","all32"))))
        for i,m in enumerate(record["students"]):
            students.append(row(label,labels[m],*(entry(panel["interaction"],f,i,2) for f in
                ("pixel_even","pixel_odd","pixel","other_pixel")),*(entry(panel[a],"all32",i,2) for a in ARMS)))
        def interval(a,k):
            v=panel[a]["levels"][k]
            return [show(v["mean"]),"["+show(v["lo"])+", "+show(v["hi"])+"]"]
        cis.append(row(label,*interval("interaction","pixel"),*interval("interaction","other_pixel"),
                       *interval("A-mean","all32")))
    table("paritylevels",totals)
    table("paritystudents",students)
    table("parityeffects",cis)
def graphics(api,plt,save):
    from matplotlib.patches import Rectangle
    from matplotlib.colors import LinearSegmentedColormap
    ink,mid,teal,warm=[api[k] for k in ("INK","MID","TEAL","WARM")]
    tag,role=PANELS[0]
    record=validate(api,tag,role);panel=record["report"]
    fig=plt.figure(figsize=(6.48,2.37))
    f=fig.add_axes([0,0,1,1],frameon=False)
    f.set(xlim=(0,648),ylim=(0,237));f.set_axis_off()
    def put(x,y,txt,sz=8.5,c=ink,mode="center",bold=False):
        f.text(x,y,txt,fontsize=sz,color=c,ha=mode,va="center",weight="bold" if bold else "normal")
    palette=LinearSegmentedColormap.from_list("accuracy",["#973e1d","#f2ad75","#f7efe0","#ebf2ee","#a1d9c9","#006454"])
    stripe=["E    First axes agree","O    First axes differ","A    Mixed across edits"]
    for i,a in enumerate(ARMS):
        t=panel[a]["levels"]
        x0=41+i*212
        put(x0+82,219,stripe[i],9,ink,"center",True)
        put(x0+82,197,"Current and previous clients",8.2,mid)
        for k,client in enumerate(CLIENT):put(x0+20+41*k,179,client,8.4,ink)
        for j,o in enumerate(ORDER):
            y=140-j*30
            put(x0-6,y+14,o,8.4,ink,"right")
            for k,client in enumerate(CLIENT):
                x=x0+41*k
                rate=t["pixel_"+o+client]["mean"]
                fill=palette(np.clip((rate-30)/70,0,1))
                light=sum(w*(v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4) for v,w in zip(fill,(.2126,.7152,.0722)))
                textcolor="white" if light<.21 else ink
                f.add_patch(Rectangle((x,y),40,29,facecolor=fill,lw=0))
                put(x+20,y+14,api["show"](rate,1),8.2,textcolor,"center",True)
                even=(j in (0,3))==(k in (0,3))
                if a!="A" and (a=="E")==even:
                    f.add_patch(Rectangle((x+.8,y+.8),38.4,27.4,edgecolor=ink,lw=1.1,facecolor="none"))
    put(327,31,"Rows give the earlier and current sentence orders.  F lists position 1 first, R lists position 2 first.",8.3,mid)
    put(327,12,"Cells show correct images (%).  Outlines mark combinations credited on every training edit.",8.3,mid)
    save(fig,"parity")
