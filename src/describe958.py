"""Documented post-hoc extension of 954. No action or database names in the ranking rule."""
import sys,re,os
from pathlib import Path
from functools import lru_cache
import fit954 as f
import score954 as score
from fit954 import r,c,lm,st,rules,ROOT
OUT=st.RESULTS/"958";DOC=ROOT/"notes/958_pre.md"
MODES=("Express","Describe")
origshape,origout,rank=rules.shape,rules.output,rules.ranked

def literal(spec):
    match=re.search(r"""['"\x60]([^'"\x60\s]{1,15})['"\x60]\s+prefix\b""",spec.get("description",""),re.I)
    return match[1] if match else None

def shape(path,source,old,dest,records):
    for rule in origshape(path,source,old,dest,records):
        yield rule
        text=literal(dest)
        if text and old["type"]==dest["type"]=="string" and "enum" not in dest:
            yield dict(rule,add=text)

def output(sym,args):
    y=origout(sym,args)
    if "add" in sym:
        assert type(y) is str and sym["add"]
        return sym["add"]+y
    return y

@lru_cache(None)
def similar(x,y):
    def stem(s):
        return re.split(r"\b(?:such as|e\.g\.|for example|for instance)",s.lower())[0].strip(" ,.")
    first,second=stem(x),stem(y)
    def ordinal(s):
        return set(re.findall(r"\b(?:first|second|third|fourth|fifth|last)\b",s))
    a,b=ordinal(first),ordinal(second)
    penalty=1.5 if a and b and not a&b else 0
    return (rules.names.sim(first,second) if first and second else 0)-penalty

def adjust(old,op,records,current,guesses,mode):
    assert guesses is None
    src=old[op]["parameters"]["properties"]
    @lru_cache(None)
    def leaf(method,path):
        d=current[method]["parameters"]
        optional=False
        for step in path:
            if step==rules.ARRAY:d=d["items"]
            else:
                optional|=step not in d.get("required",[])
                d=d["properties"][step]
        return d,optional
    @lru_cache(None)
    def value(method,path,source,drop,added):
        d,opt=leaf(method,path)
        if source is None:return -.7 if opt and mode=="Describe" else 0
        bonus=.75*bool(added)
        if mode=="Describe":
            doc=d.get("description","")
            bonus+=similar(src[source].get("description",""),doc)
            rem=re.search(r"""without\s+(?:the\s+)?(?:leading\s+)?['"\x60](.)['"\x60]""",doc,re.I)
            if rem and drop==rem[1]:bonus+=1.
        return bonus
    def modify(score,rule):
        score+=sum(value(rule["to"],tuple(path),sym.get("key"),sym.get("drop",""),sym.get("add",""))
                   for path,sym in rule["writes"])
        return round(score,10),rule
    return sorted((modify(*z) for z in rules.options(old[op],op,records,current,guesses)),key=lambda t:-t[0])

def activate(mode):
    assert mode in MODES
    assert literal(dict(description="Item with 'AA:' prefix."))=="AA:"
    assert literal(dict(description="Example: 'BB-'")) is None
    assert similar("The first letter", "The first letter")>similar("The first letter","The second letter")
    rules.shape=shape;rules.output=output
    rules.ranked=lambda old,op,records,current,guesses=None:adjust(old,op,records,current,guesses,mode)
    f.OUT=OUT

def fit(mode):
    rules.tests()
    activate(mode)
    tests=list(shape(("item",),"entry",{"type":"string"},{"type":"string","description":"Use 'Z:' prefix."},[{"entry":"a"}]))
    assert [output(k,{"entry":"a"}) for k in tests]==["a","Z:a"]
    src={**f.extra(),**c.pins([Path(__file__),DOC])}
    plans,ops=f.fit("lexical",src)
    st.export(f.pfile(mode),dict(model=mode,pins=src,job=os.environ["SLURM_JOB_ID"],plans=plans,operations=ops))

def assess(mode):
    activate(mode)
    score.assess(mode)
if __name__=="__main__":
    {"fit":fit,"score":assess}[sys.argv[1]](*sys.argv[2:])
