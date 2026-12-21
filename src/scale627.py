"""ToolACE training-only audit. No execution of data or of the released evaluation script."""
from toolace627 import *
import toolace627 as source
import math,hashlib
from functools import lru_cache
RESULT=OUT/'verified.json'
def files():
    return dict(source=pins(),analysis=sha(Path(__file__)))
def names_from_system(s):
    decoder=json.JSONDecoder()
    for pos in re.finditer(r'\[\s*\{',s):
        try:options,_=decoder.raw_decode(s,pos.start())
        except ValueError:continue
        if isinstance(options,list)and options and all(isinstance(q,dict)and 'name'in q for q in options):
            return options
    return []
# Equivalent matching and aggregation to the released script. No call evaluation.
def baseline(s):
    out={}
    for mat in re.finditer(r'(\w+)\s*\((.*?)\)',s,re.DOTALL):
        fn,args=mat.groups()
        for item in re.split(r',(?![^(]*\))',args):
            key,op,value=item.partition('=')
            if op:out.setdefault(fn,{})[key.strip()]=value.strip()
    return out
def hit(target,answer):
    y=baseline(target);p=baseline(answer)
    a=sum(name in p for name in y)
    b=sum(key in p.get(name,{})for name in y for key in y[name])
    c=sum(p.get(name,{}).get(key)==arg for name,v in y.items()for key,arg in v.items())
    n=sum(map(len,y.values()))
    return [a,len(y),b,n,c,n]
def arglist(s):
    # Return the top-level fields and suffix up to the first balanced close.
    pieces=[];stack=[];quote='';escape=False;begin=0
    for i,c in enumerate(s):
        if quote:
            if escape:escape=False
            elif c=='\\':escape=True
            elif c==quote:quote=''
        elif c in ('"',"'"):quote=c
        elif c in '[{(':stack.append({'[':']','{':'}','(':')'}[c])
        elif not stack and c==')':
            part=s[begin:i].strip()
            if part:pieces.append(part)
            return pieces,s[i+1:].strip()
        elif c in '])}':
            if not stack or stack.pop()!=c:raise ValueError
        elif not stack and c==',':
            pieces.append(s[begin:i].strip());begin=i+1
    raise ValueError
def parsed(s,names):
    # Preserve names exactly, including spaces, parentheses and non-ASCII text.
    if not(s.startswith('[')and s.endswith(']')):return None
    x=s[1:-1].strip();calls=[]
    ordered=sorted(set(names),key=lambda k:(-len(k),k))
    try:
        while x:
            name=next((n for n in ordered if x.startswith(n)and x[len(n):].lstrip().startswith('(')),None)
            if name is None:return None
            fields,x=arglist(x[len(name):].lstrip()[1:])
            params={}
            for w in fields:
                k,op,v=w.partition('=');k=k.strip();v=v.strip()
                if not op or not k or not v or k in params:return None
                params[k]=v
            calls.append((name,params))
            if x:
                if not x.startswith(',')or not x[1:].strip():return None
                x=x[1:].strip()
    except ValueError:return None
    return calls
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).lower().split())
def documented(name,records):
    options={hx(z):z for z in records if z['name']==name}
    if len(options)!=1:return None
    return next(iter(options.values()))
def classify(r):
    t=r['tools'];x=r['x'];s=x['system'];a,b=x['conversations'][:2]
    assert a['from']=='user'and b['from']=='assistant'
    prompt=a['value'];answer=b['value'].strip()
    public=names_from_system(s);advert=[z['name']for z in public]
    result=parsed(answer,advert)
    y=baseline(answer)
    names=[k for k,p in result]if result else []
    full=[hx(z)for k in names if(z:=documented(k,public))]
    ref=dict(result or [])
    row=dict(i=r['i'],q=hx(norm(prompt)),pair=hx([s,prompt]),interface=sorted(map(hx,public)),candidates=sorted(set(advert)),
            correct=names,spec=full,legacy=sorted(y))
    cost=dict(rows=1,all_names=int(all(n in s for n in t)),sys_seen=int(bool(public)),
        sys_match=int(set(t)==set(advert)),collision=int(len(set(advert))<len(advert)),schema=len(advert),
        bracket=int(answer.startswith('[')and answer.endswith(']')),public_any=int(bool(y)),public_fn=len(y),
        public_param=sum(map(len,y.values())),strict=int(bool(result)),empty=int(result==[]),
        strict_calls=len(names),strict_param=sum(len(v)for k,v in result or []),
        multi=int(len(names)>1),repeat=int(len(set(names))<len(names)),no_arg=sum(not v for k,v in result or []),
        no_args_only=int(bool(result)and not any(v for k,v in result)),unambiguous=int(bool(result)and len(names)==len(full)),
        strict_missed=int(bool(result)and not y),parsed_other=int(not result and bool(y)),
        non_single_name=int(any(not re.fullmatch(r'\w+',k)for k in names)),external_name=int(bool(set(y)-set(advert))),
        recovered_names=int(bool(result)and set(ref)==set(y)),recovered_dict=int(bool(result)and ref==y),
        faithful=int(bool(result)and ref==y and len(names)==len(set(names))))
    return row,cost
def overlap(sets):
    return [[len(a&b)for b in sets]for a in sets]
def main():
    tic=time.monotonic();sig=files()
    # Auditable examples with no actual functions.
    x='[count(items=["a", "b"])]'
    assert parsed(x,['count'])==[('count',{'items':'["a", "b"]'})]
    example='[Weather Report(city="Paris")]';wrong='[Sales Report(city="Paris"), unrelated(n=3)]'
    assert parsed(example,['Weather Report','Sales Report'])!=parsed(wrong,['Weather Report','Sales Report','unrelated'])
    assert hit(example,wrong)==[1]*6
    assert baseline('[time()]')=={}
    assert hit('[send(x=1), send(x=2)]','[send(x=2)]')==[1]*6
    dataset=records();scores=[];stages=[];total=collections.Counter()
    for i,group in enumerate(dataset):
        stats=collections.Counter();parts=[]
        for r in group:
            row,cost=classify(r)
            stats.update(cost);parts.append(row)
        stages.append(parts);scores.append(dict(stats));total.update(stats)
    metrics={}
    for f in ('q','pair','candidates','interface','correct','spec','legacy'):
        groups=[{v for r in group for v in ([r[f]]if f in ('q','pair')else r[f])} for group in stages]
        older=set()
        per=[]
        for group,vals in zip(stages,groups):
            seq=[[r[f]]if f in ('q','pair')else r[f]for r in group]
            seen=sum(bool(set(z)&older)for z in seq)
            joint=sum(bool(set(z)&older)and bool(set(z)-older)for z in seq)
            allold=sum(bool(z)and set(z)<=older for z in seq)
            per.append(dict(past=len(older),unique=len(vals),repeated=len(vals&older),any=seen,mixed=joint,only=allold))
            older|=vals
        metrics[f]=dict(distinct=len(older),matrix=overlap(groups),by=per)
        print(f,len(older),[(d['unique'],d['any'],d['mixed'])for d in per],flush=True)
    print('total',dict(total),flush=True)
    assert sig==files()
    print('verified',put(RESULT,dict(pins=sig,job=os.environ['SLURM_JOB_ID'],rows=hx(stages),by=scores,total=dict(total),
           overlap=metrics,illustration=hit(example,wrong),seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);main()
