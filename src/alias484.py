"""Learn a reversible identifier map only from visible keys and their accepted uses."""
from catalog480 import names,rename,slots,pieces
from fractions import Fraction
from collections import Counter
import re
STOP=set(('a an the and or of to for in on as at from by with about without than over under above below every all '
           'is are was were be been being can could should would will shall must may have has had not do does did '
           'show give tell find get return select list provide print display please me i want need know like retrieve '
           'what who where which when why how many much any there they their his her it its them that this these those '
           'different distinct each only also along well order ascending descending sorted sort ordered alphabetical '
           'alphabetically between both number numbers total average mean count sum min max maximum minimum smallest '
           'largest highest lowest least most greater less more than lower higher top first last one two three four '
           'information data same value values out result results equal equals include including per such whose '
           'having based rows row column columns table tables records record database according sql').split())
def split_words(q):
    s=re.sub(r'([a-z])([A-Z])',r'\1 \2',q).lower()
    return [x for x in re.findall(r'[a-z]+',s)if len(x)>=2]
def core(s):return s[:-1] if len(s)>=4 and s.endswith('s') and not s.endswith('ss')else s
def context(visible,examples):
    tables={v.lower()for v,_ in visible['tables']}
    fields={n.lower()for _,cols in visible['tables']for n,t in cols}
    assert set(slots)<=fields
    by={k:[]for k in slots}
    for q,stmt in examples:
        found=names(stmt);[key]=found&set(slots)
        values=[t for t in pieces.findall(stmt)if t.startswith(("'",'"'))]
        excluded=set(tables)|((found&fields)-set(slots))|set(values)
        exclude={core(t)for x in excluded|STOP for t in split_words(x)}
        words=list(dict.fromkeys(core(t)for t in split_words(q) if t not in STOP and core(t)not in exclude))
        by[key].append((q,words))
    return by,fields|tables
def compile_view(visible,examples):
    by,used=context(visible,examples)
    order=sorted(slots,key=lambda k:[q for q,_ in by[k]])
    assert [q for q,_ in by[order[0]]]!=[q for q,_ in by[order[1]]]
    hist={k:Counter(t for _,words in by[k]for t in words)for k in slots}
    rate=lambda k,t:Fraction(hist[k][t],max(len(by[k]),1))
    labels={};details={}
    for j,k in enumerate(order):
        alt=order[1-j];found=hist[k]
        good=[t for t in found if rate(k,t)>rate(alt,t)]
        best=sorted(good,key=lambda w:rate(alt,w)-rate(k,w))[:3]
        chosen=[w for w in found if w in best]
        label='col_'+('_'.join(chosen)if chosen else 'feature_'+str(j+1))
        collision=label in used
        while label in used:label='x_'+label
        used.add(label);labels[k]=label
        details[k]=dict(words=chosen,empty=not bool(chosen),collision=collision)
    assert len(set(labels.values()))==2
    return labels,details
def schema(vis,labels):
    pairs=dict(zip(slots,sorted(labels.values())))
    return dict(tables=[[t,[[pairs.get(n,n),kind]for n,kind in cols]]for t,cols in vis['tables']],fks=vis['fks'])
def glossary(labels):
    return '\n'.join('Column '+k+' means '+labels[k]+'.'for k in slots)+'\n'
def deploy(query,labels):
    if not query:return None,'none'
    if set(slots)&names(query):return None,'opaque'
    inv={v:k for k,v in labels.items()}
    if not names(query)&set(inv):return query,'unchanged'
    return rename(query,inv),'translated'
def audit(visible,examples):
    labels,meta=compile_view(visible,examples)
    inverse=dict(zip(slots,slots[::-1]))
    other=[[q,rename(s,inverse)]for q,s in examples]
    swapped,_=compile_view(visible,other)
    assert all(labels[k]==swapped[v]for k,v in inverse.items())
    assert schema(visible,labels)==schema(visible,swapped)
    for q,s in examples:
        a=rename(s,labels);back,tag=deploy(a,labels)
        assert tag=='translated'and back==s
    return labels,meta
