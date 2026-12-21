"""Separate verified-style call targets from natural requests and tool documentation. No code execution."""
from api_survey import process,OUT,write,hashid,load
from collections import Counter,defaultdict
import sys,json,math,re
MORE=re.compile(r'(?i)invest|interest|dividend|safety|resistance|electric|weapon|force|linear_combination_of_masses|structural|chemical|income|charge|medical|heat_|stress|health|trial|stock|trade|game_score_prediction|respiratory|opioid|detect|fever|population|fire|forest|death|password|login|authenticate|authentication|ssh|network|server|ping_|vulner|breach|radiation|circuit|dynamite|forecast|bomb|projectile|election|voltage|battery|fuel|launch|energy|power_consumption|market|currency|insurance|hazard|medicine|fatal|cancer|mortgage|pharma|discount|growth|liquid|risk|loan|density|financial|climate|health|disease|blood|gravity|proton|reactor|birth|rocket|solar|current_|debt')
def canonical(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)
def record(t):
    name=t['name']
    if MORE.search(name)or not re.fullmatch('[a-z_][a-z_0-9]{0,63}',name):raise ValueError('name')
    params=t['parameters']
    if type(params)!=dict or not params:raise ValueError('no params')
    if 'properties'in params and type(params['properties'])==dict:params=params['properties']
    specs={}
    for v,p in params.items():
        if not re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,54}',v)or not isinstance(p,dict):raise ValueError('param')
        specs[v]=dict(type=str(p.get('type','')),description=str(p.get('description','')))
    if not specs or len(specs)>7:raise ValueError('size')
    doc=dict(name=name,description=t['description'],parameters=specs)
    if len(canonical(doc))>1300:raise ValueError('length')
    return doc
def ascall(a):
    if not isinstance(a,dict)or not a:raise ValueError('empty')
    if len(canonical(a))>330 or any(MORE.search(str(k))for k in a):raise ValueError('value')
    return a
def candidates():
    out=[];checks=Counter();docs=defaultdict(Counter)
    for row in process():
        try:
            if MORE.search(row['q'].replace(' ','_')):raise ValueError('query')
            if len(row['answer'])>2:raise ValueError('many')
            targets=sorted([dict(name=x['name'],arguments=ascall(x['arguments']))for x in row['answer']],key=lambda v:v['name'])
            if len({v['name']for v in targets})!=len(targets):raise ValueError('repeated')
            desc={t['name']:record(t)for t in row['tools']if t['name']in {v['name']for v in targets}}
            if len(desc)!=len(targets)or not all(set(v['arguments'])<=set(desc[v['name']]['parameters'])for v in targets):raise ValueError('schema')
            for k,v in desc.items():docs[k][canonical(v)]+=1
            out.append((row['uid'],row['q'],targets,desc))
        except (ValueError,KeyError,TypeError,AttributeError)as e:checks[str(e)[:25]]+=1
    print('initial',len(out),checks)
    common={k:load(v.most_common()[0][0])for k,v in docs.items()}
    rows=[];kept=set()
    for uid,q,target,desc in out:
        if not all(desc[k]==common[k]for k in desc):continue
        kept.update(desc)
        rows.append(dict(uid=uid,q=q,answer=target))
    return rows,{k:common[k]for k in sorted(kept)}
def count(rows):
    one=Counter();pairs=Counter()
    for x in rows:
        names=tuple(t['name']for t in x['answer'])
        if len(names)==2:pairs[names]+=1
        else:one[names[0]]+=1
    return one,pairs
def run():
    items,docs=candidates()
    singles,pairs=count(items)
    print('kept',len(items),len(docs),sum(singles.values()),len(singles),sum(pairs.values()),len(pairs))
    print('pair multiplicity',Counter(pairs.values()).most_common(10))
    for k in [1,2,4,8,16,32]:
        enough={a:b for a,b in singles.items()if b>=k}
        usable={a:b for a,b in pairs.items()if set(a)<=set(enough)}
        print('at least',k,len(enough),sum(enough.values()),len(usable),sum(usable.values()))
    print('frequent',pairs.most_common(6))
    print('schemas',[(k,list(docs[k]['parameters'])) for k in sorted(docs,key=lambda x:-singles[x])[:6]])
    write(OUT/'eligible265.json',items);write(OUT/'pages265.json',docs)
if __name__=='__main__':run()
