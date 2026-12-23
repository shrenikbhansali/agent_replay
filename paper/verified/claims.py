"""Attach text-level evidence for the main empirical estimates.

A check binds a written number to a report field in the stated paragraph.
Verifying the interpretation and the design requires reading the paper.
"""
import json,re
def registry(api):
    root=api["HERE"]
    result,show=api["result"],api["show"]
    records=[]
    text={}
    def add(tex,anchor,tag,route,sign=1,decimals=2,ci=False):
        if tex not in text:text[tex]=api["record"](root/(tex+".tex")).read_text().split("\n\n")
        candidates=[s for s in text[tex] if anchor in s]
        assert len(candidates)==1,(tex,anchor,len(candidates))
        src=result(tag)
        target=src
        # A wildcard denotes an equal-model average, e.g. a sample mean per learner.
        if "*" in route:
            assert not ci
            paths=route.split("/*/")
            assert len(paths)==2 and paths[0]=="results" and src["models"]==api["MODELS"]
            values=[]
            for model in src["models"]:
                point=src["results"][model]
                for attr in paths[1].split("/"):point=point[attr]
                values.append(point["mean"])
            target=dict(mean=sum(values)/len(values))
        else:
            for attr in route.split("/"):target=target[attr]
        if isinstance(target,(float,int)):target={"mean":target}
        value=target["mean"]*sign
        expected=show(abs(value),decimals)
        if ci:
            lo,hi=sorted((sign*target["lo"],sign*target["hi"]))
            expected+=" ["+show(lo,decimals)+", "+show(hi,decimals)+"]"
        pattern=r"(?<![\d.])"+re.escape(expected.split(" ")[0])+r"(?!\d)"
        if ci:pattern+=r"[^0-9\[\]]{0,60}"+re.escape(expected.split(" ",1)[1])
        assert re.search(pattern,candidates[0]),(tex,tag,route,expected)
        records.append(dict(file=tex+".tex",anchor=anchor,source="results/program/"+tag+".json",
                     field=route,mean=target["mean"],reported=expected,direction=sign,interval_checked=ci,
                     paragraph=text[tex].index(candidates[0])+1))
    def level(file,anchor,tag,arm,key,sign=1,places=2,ci=False):
        add(file,anchor,tag,"report/"+arm+"/levels/"+key,sign,places,ci)
    def item(tag,arm,key,sign=1,places=2,ci=False):
        level(file,anchor,tag,arm,key,sign,places,ci)
    file="opening";anchor="abstract"
    item("1106/seven","Min","other_pixel_X",places=0)
    item("1106/seven","Coin","other_pixel_X")
    add(file,anchor,"1107/sample","results/*/sample/copy_X",decimals=1)
    item("1106/seven","One-Min","primary",-1,1)
    item("1119/seven","optimizer_A","copy_X",-1,1)
    file="experiments";anchor="Nearly identical"
    item("1106/seven","Min","other_pixel_X")
    item("1106/seven","Coin","other_pixel_X")
    item("1106/seven","Coin-Min","pixel_all",ci=True)
    for a in ("Min","Coin"):item("1131/seven",a+"/Layer","pixel_all")
    for arm,key,ci in (("Min","exact_in_all",False),("Min_in-Coin","pixel_all",True)):
        add(file,"caller with a converter","1145/policies","results/1106/report/"+arm+"/levels/"+key,ci=ci)
    anchor="Two different prompts."
    for k in ("Min","One"):item("1106/seven",k,"primary")
    item("1106/seven","One-Min","primary",-1,ci=True)
    item("1106/seven","One-Min","pixel_X")
    for key in ("copy_X","pixel_X","valid_X"):
        add(file,"question exceptional","1107/sample","results/*/sample/"+key,-1 if key=="valid_X" else 1)
    anchor="On Granite we try"
    for k in ("up10","down10"):add(file,anchor,"1107/granite","results/gr8/census/copy_X/"+k,decimals=0)
    add(file,anchor,"1135/granite","contrasts/stats/pixel_all/pair")
    for k in ("X3","Loss"):
        add(file,anchor,"1107/granite","results/gr8/forecast/pixel_all/within/scores/"+k+"/concordance",sign=100)
    anchor="11,125"
    for k in ("share","share_i","lost"):
        add(file,anchor,"1000/seven","success_weighted/"+k,ci=k=="lost")
    anchor="1,603"
    item("1111/gseven","Coin-High","pixel_all",ci=True)
    anchor="516 successful"
    for a in ("First","Last","Full"):item("1101/primary",a,"pixel_all")
    file="dynamics";anchor="immediately and by"
    item("1119/seven","immediate","copy_X",-1)
    item("1119/seven","optimizer_A","copy_X",-1,ci=True)
    item("1119/seven","optimizer_A","pixel_all",ci=True)
    anchor="Restart AdamW"
    for arm in ("Continue","Resume","Omit"):item("1122/seven",arm,"copy_X",-1)
    anchor="128 new edits"
    for arm in ("Min","One"):item("1117/seven",arm,"exact_X")
    anchor="Averaged over both"
    for k in ("log","total"):item("1118/seven","One-Min_"+k,"pixel_all",ci=True)
    file="transfer";anchor="Fewer obvious errors."
    for key in ("primary","X","legal_error"):
        item("1106/dseven","Coin-Min",key,-1 if key=="primary" else 1,ci=True)
    anchor="caller repair?"
    item("1106/dseven","Coin-Min","alignedX",-1,ci=True)
    anchor="changing that turn"
    for k in ("Agree","Large","AL-Agree","Large-Agree"):item("1124/moment7",k,"X")
    add(file,anchor,"1133/moment7","others/Large/Large-Agree/pooled/levels/primary",-1)
    for k in ("X","alignedX"):item("1134/moment7","missing/Large-Agree",k,1 if k=="X" else -1)
    anchor="returning the exact opposite train set"
    item("1062/seven","Half-T/A_db","opposite_X",-1,ci=True)
    anchor="We update seven instruction"
    for a in ("Same","Different"):item("1121/seven",a,"Seen_unequal_other_pixel")
    for name in ("Seen","New"):item("1121/seven","Mix",name+"_all32")
    anchor="matching every triple"
    for k in ("pixel_even","pixel_odd"):item("1138/five","interaction",k)
    item("1138/five","A-mean","all32")
    for key in ("Original","Name"):
        add(file,"Sorting by axis name","1145/policies","results/1138/report/O-E/levels/"+key+"_pixel",-1 if key=="Name" else 1)
    anchor="identify test calls"
    add(file,anchor,"1128/primary","conditions/behavior/results/other_pixel/balanced",ci=True)
    add(file,"Reassigning geographic","1139/full","conditions/behavior/results/other_pixel/balanced",ci=True)
    add(file,"Reassigning geographic","1139/once","conditions/behavior/results/other_pixel/balanced",ci=True)
    anchor="19 of 20 directed pairs"
    for key in ("pixel","pixel_even","pixel_odd"):
        add(file,anchor,"1142/once","totals/all/report/interaction/levels/"+key,ci=key=="pixel")
    return records


def export(api):
    entries=registry(api)
    dest=api["TAB"]/"claims.json"
    api["generated"](dest,(json.dumps(entries,sort_keys=True,indent=1)+"\n").encode())
    print(len(entries),"checked quantities in the main text")

