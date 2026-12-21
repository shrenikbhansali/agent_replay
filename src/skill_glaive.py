"""Inventory and strict normalization of single-intent utility calls. Never evaluate templates or outputs."""
from skill_census import DIR,OUT,load,ok,passes,read,sha,record,MORE,canonical,ascall,write,Counter,defaultdict,re
from api_survey import hashid
import json
SRC=DIR/'glaive'/'glaive-function-calling-v2.json'
FIRST=re.compile(r'^\s*USER:\s*(.*?)\s*ASSISTANT:\s*<functioncall>\s*(.*?)\s*<\|endoftext\|>',re.S)
CALL=re.compile(r'''^\s*\{\s*"name":\s*"([a-z_][a-z_0-9]{0,63})"\s*,\s*"arguments":\s*'(\{.*\})'\s*\}\s*$''',re.S)
FOCUS=re.compile(r'calculate_|^convert_(?:length|distance|mass|weight|units?|volume|speed|temperature|metric)|^get_(?:average|median|mean|length|area|volume|sum|fraction|triangle)|^(?:factorial|count|reverse|sort|translate_text|find_(?:longest|shortest|max|min|sum|prime|average|largest|smallest|factorial|gcd|lcm)|check_(?:prime|palindrome)|generate_(?:fibonacci|sequence|prime)|is_)')
SAFE=re.compile(r'(?i)loan|tax|health|bmi|bmr|fuel|loss|income|saving|risk|mileage|shipping|speed|interest|profit|discount|mortgage|stock|retirement|carb|calorie|exchange|commission|bill|rent|capital|pay|invest|currency|age|tip|price|cost|sleep|grade|debt|weather|random|date|credit|ip_address|binary|weight_loss|metabolic|tax|alcohol|dollar|pay|budget|driving|cost|astrono|astral|due_day|national|route|shipping|elevation|geograph|address|flight|ticket|loan|number_plate|horoscope|temperature_index|macro|car_payment|speed|moving_average|distance_between|earth|city|cities|url|timezone|country|latitude|birthday|mortality|irrigation|coordinate|feet_per_second|marathon')
def pages(text):
    s=text[text.index('{'):].strip()
    decoder=json.JSONDecoder()
    while s:
        v,b=decoder.raw_decode(s)
        yield v
        s=s[b:].lstrip(', \n\t')
def parse(o,i):
    h=FIRST.match(o['chat'][:1900])
    if not h:return
    q,answer=h.groups()
    if ':'in q and 'ASSISTANT:' in q:return
    call=CALL.match(answer)
    if not call:return
    name,raw=call.groups()
    if not FOCUS.match(name)or SAFE.search(name)or MORE.search(name):return
    if not 10<=len(q)<450 or not passes(q)or MORE.search(q.replace(' ','_')):return
    if not passes(raw)or not passes(name):return
    arg=ascall(load(raw))
    cards=[v for v in pages(o['system'])if v['name']==name]
    if len(cards)!=1:return
    t=cards[0]
    if not(ok(t)and passes(canonical(t)))or MORE.search(t['description'].replace(' ','_')):return
    card=record(t)
    if not set(arg)<=set(card['parameters']):return
    schema=hashid(canonical(card))[:14]
    sig=tuple(sorted(card['parameters']))
    return dict(uid='gl'+str(i),q=q,name=name,arg=arg,card=card,schema=schema,sig=sig)
def generate():
    assert sha(SRC)=='e9b5d671812b5ca2fbd7b625a37d5c99a19576c37252cdc806defe256aea6dad'
    seen=set()
    for i,o in enumerate(read(SRC)):
        try:x=parse(o,i)
        except (ValueError,KeyError,TypeError,IndexError,AttributeError,RecursionError):continue
        if x:
            k=' '.join(x['q'].lower().split())
            if k not in seen:yield x
            seen.add(k)
def census():
    rows=list(generate())
    counts=Counter(x['name']for x in rows)
    sigs=Counter((x['name'],x['sig'])for x in rows)
    groups=Counter(x['schema']for x in rows)
    print('counts',len(rows),len(counts),len(sigs),len(groups),flush=True)
    print('tops',counts.most_common(18),flush=True)
    profile=[]
    for k in sorted(counts):
        hist=Counter(canonical(x['sig'])for x in rows if x['name']==k)
        dist=Counter(x['schema']for x in rows if x['name']==k)
        profile.append([k,counts[k],len(hist),len(dist),max(hist.values()),max(dist.values())])
    overlap={k:sum(t for key,t in sigs.items()if t>=k)for k in (2,4,8,16,32)}
    print('repeats',overlap,flush=True)
    write(OUT/'glaive280_inventory.json',dict(profile=profile,sections=overlap))
if __name__=='__main__':census()

