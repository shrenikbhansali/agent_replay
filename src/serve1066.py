"""Execute only validated, bounded map requests. One process per CPU check, no remote call."""
import sys,os,json,hashlib,math,subprocess
from pathlib import Path
import atlas1066 as d
from geoenv1065 import ENV
from map1065 import ROOT,WMS,encode,swap,request,sha
HERE=Path(__file__).resolve()
def render(lines):
    w=WMS()
    ref=json.loads(d.OUT.read_bytes())
    assert w.build==ref["server"] and d.pins()==ref["pins"]
    out=[]
    for k,v in lines:
        assert type(k)==int and 0<=k<=2 and d.valid(v)
        x,mask=w.run(k,v["BBOX"],*d.unpack(v))
        assert x["parameters"]==request(k,v["BBOX"],*d.unpack(v))
        out.append(x)
    return out
def dispatch(records):
    assert __debug__
    assert all(type(k)==int and 0<=k<=2 and d.valid(v) for k,v in records)
    if not records:return []
    env=dict(PROJ_NETWORK="OFF",PROJ_DATA=str(ENV/"share/proj"),GDAL_DATA=str(ENV/"share/gdal"),
          LD_LIBRARY_PATH=str(ENV/"lib"),PATH=str(ENV/"bin")+":/usr/bin:/bin",
          OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONNOUSERSITE="1",
          PYTHONDONTWRITEBYTECODE="1",PYTHONPATH=str(ROOT/"src"),LANG="C.UTF-8",LC_ALL="C.UTF-8")
    raw=subprocess.check_output([str(ENV/"bin/python"),"-B",str(HERE)],input=d.dump(records).encode(),
                  env=env,timeout=1200,cwd=ROOT)
    response=json.loads(raw)
    assert len(response)==len(records)
    for (k,v),t in zip(records,response):
        assert t["parameters"]==request(k,v["BBOX"],*d.unpack(v))
        assert t["dimensions"]==d.unpack(v)[:2] and t["bytes"]>0
        assert 0<=t["foreground"]<=math.prod(t["dimensions"])
        assert len(t["pixels"])==len(t["png"])==64
    return response
def equal(x,t):
    return x["dimensions"]==t["dimensions"] and x["pixels"]==t["pixels"]
def signature(k,v):return d.hx([k,v]) if v is not None else ""
def scores(x,w,c,p,v,renders,ref):
    truth=d.intended(x,w,c);other=d.intended(x,1-w,c)
    good=ref[x["key"]][str(w)+"new"][c];bad=ref[x["key"]][str(1-w)+"new"][c]
    assert not equal(good,bad) and good["foreground"]>0 and bool(bad["foreground"])==x["dual"]
    valid=v is not None
    image=renders[signature(c,v)] if valid else None
    fg=valid and image["foreground"]>0
    displayed=valid and d.unpack(v)==x["new"]
    geo=valid and v["BBOX"]==truth["BBOX"]
    wrong=valid and v["BBOX"]==other["BBOX"]
    copy=valid and tuple(v["BBOX"])==encode(d.area(x,w),p)
    rgb=valid and equal(image,good)
    transpose=valid and equal(image,bad)
    exact=valid and v==truth
    if exact:assert rgb and image["png"]==good["png"]
    if displayed and wrong:assert transpose
    assert not(rgb and transpose) and not(geo and wrong) and exact==(geo and displayed)
    assert copy==(wrong if (c==1)^(p==1) else geo)
    if rgb:assert fg
    # BBOX repair can preserve all settings exactly if and only if they were generated correctly.
    fixed=valid and d.obj(d.area(x,w),c,d.unpack(v))==truth
    assert fixed==displayed
    fields=dict(valid=valid,nonempty=fg,blank=valid and not fg,parse_fail=not valid,display=displayed,
          geo=geo,wrong_geo=wrong,copy=copy,pixel=rgb,other_pixel=transpose,exact=exact,
          weak=fg and displayed,weak_false=fg and displayed and not exact,wrong_nonempty=fg and not rgb,
          wrong_visible=fg and transpose,repair=fixed)
    assert sum(fields[a] for a in ("parse_fail","pixel","wrong_nonempty","blank"))==1
    return {name:int(v0) for name,v0 in fields.items()}
def calculate(task,ref,decoded):
    cache={}
    for panel,lst in decoded.items():
        seq=d.sequence(task,panel);assert len(lst)==len(seq)
        for (x,w,c,p),v in zip(seq,lst):
            if v is None:continue
            assert d.valid(v)
            assert cache.setdefault(signature(c,v),[c,v])==[c,v]
    records=list(cache.values())
    actual=dispatch(records)
    renders=dict(zip(cache,actual))
    z={}
    for panel,lst in decoded.items():
        seq=d.sequence(task,panel);entries=[];tokens=[]
        for (x,w,c,p),v in zip(seq,lst):
            entries.append(scores(x,w,c,p,v,renders,ref))
            tokens.append(signature(c,v))
        n=8 if panel in ("Dual","Alias") else 4
        assert len(entries)%n==0
        metrics={k:[[v[k] for v in entries[j:j+n]] for j in range(0,len(lst),n)] for k in entries[0]}
        z[panel]=dict(grades=metrics,transactions=tokens,decoded=d.hx(lst))
    return z,renders
def sanity():
    task,ref=d.checked()
    sample={k:t[:3] for k,t in task.items()}
    invalid=[None,"path",{},dict(BBOX=[-1,2,4,1],WIDTH=96,HEIGHT=96,BGCOLOR=d.BGS[0])]
    setting=d.intended(sample["Dual"][0],0,0)
    for k,v in (("BGCOLOR",[]),("HEIGHT",True),("WIDTH",900),("BBOX",[5,2,7,2.001]),
                ("BBOX",[0,1,2,10**4096]),("BBOX",[0.00004,1,2,5]),("BBOX",[1,False,3,4])):
        invalid.append(dict(setting,**{k:v}))
    for v in invalid:assert not d.valid(v)
    correct={panel:[d.intended(x,w,c) for x,w,c,p in d.sequence(sample,panel)] for panel in ("Dual","Alias","Single")}
    copy={panel:[d.intended(x,w,p) for x,w,c,p in d.sequence(sample,panel)] for panel in correct}
    for prop,perfect in ((correct,True),(copy,False)):
        results,rendered=calculate(sample,ref,prop)
        for k,info in results.items():
            seq=d.sequence(sample,k)
            for i,(x,w,c,p) in enumerate(seq):
                a=int(perfect or (c==1)==(p==1))
                def at(name):
                    return info["grades"][name][i//len(info["grades"][name][0])][i%len(info["grades"][name][0])]
                assert at("pixel")==at("exact")==a and at("other_pixel")==1-a
                assert at("weak")==int(bool(a or k!="Single"))
                assert at("weak_false")==int(k!="Single" and not a)
        print("verified",perfect,len(rendered),flush=True)
if __name__=="__main__":
    if len(sys.argv)==1:
        inp=json.load(sys.stdin)
        sys.stdout.write(d.dump(render(inp)))
    elif sys.argv[1]=="sanity":sanity()
    else:raise ValueError()
