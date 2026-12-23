"""Construct paired code-generation inputs from the permitted AppWorld training archive."""
import sqlite3,os,gzip,sys,math,json,collections,re,random,hashlib,functools
from pathlib import Path
from bxproof import ROOT,sha,load
DATA=ROOT/'results/program/1180/7926309'
PLAN=ROOT/'notes/1181_pre.md'
OUT=ROOT/'results/program/1181'
CAP=1024
LIMIT=3000
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def pins(model):
    paths=[DATA/'checked.json',Path(__file__),PLAN,ROOT/'env'/(model+'.json'),
           *[ROOT/'src'/(name+'.py')for name in ('agent1181','live1181','program1180','apps1180',
                    'apps1177','apps1155','cxlearn938','cx937','lmcore','successor1168')],ROOT/'jobs/live1181.sh']
    if model=='qwen3':paths.append(ROOT/'src/qwen_panel.py')
    return {str(f.relative_to(ROOT)):sha(f)for f in paths}
@functools.lru_cache(None)
def materials():
    rec=load(DATA/'checked.json')
    assert (rec['train'],rec['dev'],rec['documented'],rec['full'])==(84,57,457,28)
    for f,h in rec['sources'].items():assert sha(ROOT/f)==h
    for name,h in rec['files'].items():assert sha(DATA/name)==h
    def get(name):
        with gzip.open(DATA/(name+'.json.gz'),'rt')as f:return json.load(f)
    train,dev,catalog=map(get,('train','dev','catalog'))
    assert len(train)==84 and len(dev)==57 and len(catalog)==457
    assert all(set(t)=={'public','tid'}for t in dev)
    assert not {t['scenario']for t in train}&{t['tid'].split('_')[0]for t in dev}
    return train,dev,catalog
STOP=set('the and is this for with from to of or in it my i me you if have do how on a an please all for can would that by be any as so them at also just get will want now each into know using those take show'.split())
@functools.lru_cache(30000)
def terms(s):
    def stem(x):return x[:-1]if len(x)>3 and x.endswith('s')else x
    return frozenset(stem(k)for k in re.findall(r'[a-z0-9]+',s.lower())if k not in STOP and len(k)>1)
def instruction(z):return z['public']['instruction']
def idf(corpus):
    counts=collections.Counter(k for x in corpus for k in x)
    return {k:1+math.log((len(corpus)+1)/(1+v))for k,v in counts.items()}
def similarity(a,b,weight):
    overlap=sum(weight.get(k,1)for k in sorted(a&b))
    return overlap/math.sqrt(max(1,len(b)))
def select(t,bank,docs):
    q=terms(instruction(t))
    candidates=[v for v in bank if v['scenario']!=t['tid'].split('_')[0]]
    assert len(candidates)in (81,84)
    weights=idf([terms(instruction(v))for v in candidates])
    best=sorted(candidates,key=lambda v:(-similarity(q,terms(instruction(v)),weights),digest(v['tid'])))
    near=best[0]
    names={k:terms(k)for k in docs}
    exposed={k:terms(k+' '+d['description'])for k,d in docs.items()}
    wts=idf(list(exposed.values()))
    prior=collections.Counter(call for d in candidates for call in sorted(set(d['calls'])))
    def rank(k):
        return (-int(k.startswith('supervisor.')), -(1.4*similarity(q,names[k],wts)+
                .65*similarity(q,exposed[k],wts)+.25*math.log(1+prior[k])),k)
    return near,sorted(docs,key=rank)
def docstring(name,d):
    args=', '.join(x['name']+(''if x['required']else'?')for x in d['params'])
    fields=', '.join(map(str,d['fields']))
    return name+'('+args+')'+(' -> '+fields if fields else'')
SYSTEM=('Write one complete Python program to carry out the user request in the local AppWorld simulator. '
        'Return code only. Use the documented simulated APIs via apis.app_name.api_name(keyword=value). '
        'The API objects already exist. No imports. Responses are dictionaries or lists, use indexing. '
        'Make every necessary API call yourself. Handle login when needed and inspect earlier results in your program. '
        'Do not change unrelated data. At the end report the appropriate status and answer with the supervisor completion API. '
        'Use standard Python, loops, comprehensions, Counter, defaultdict, DateTime and pendulum. '
        'Write the executable body, with no outer function or commentary.')
def render(task,near,docs,display):
    sections=['Available API signatures (optional arguments marked ?, response fields after ->). '
              'You may use other documented AppWorld APIs too.\n'+'\n'.join(docs)]
    if display:sections.append('A different, previously solved training task. Adapt only what is relevant.\n'
                                +instruction(near)+'\n'+near['code'])
    sections.append('Current simulated supervisor\n'+json.dumps(task['public']['contact'],sort_keys=True))
    sections.append('Current request\n'+instruction(task))
    return [dict(role='system',content=SYSTEM),dict(role='user',content='\n\n'.join(sections))]
def examples(tk,split):
    import cxlearn938 as l
    train,dev,docs=materials()
    assert split in ('train','dev')
    cases=train if split=='train'else dev
    rows=[]
    for t in cases:
        near,names=select(t,train,docs)
        assert near['tid']!=t['tid']
        parts=[docstring(k,docs[k])for k in names[:48]]
        for count in (48,42,36,30,24,18,12,8):
            views=[render(t,near,parts[:count],v)for v in (False,True)]
            ids=l.inputs(tk,views)
            if max(map(len,ids))<=LIMIT:break
        else:raise ValueError('context budget')
        item=dict(key=digest(t['tid']),query=digest(t['public']),neighbor=digest(near['tid']),
                  docs=count,views=views,ids=ids)
        if split=='train':
            item['code']=t['code']
            item['coverage']=len(set(t['calls'])&set(names[:count]))/len(set(t['calls']))
        rows.append(item)
    return rows
def training(tk,arm,seed):
    import cxlearn938 as l
    if arm=='base':return [],None
    assert arm in ('independent','example','mix')
    samples=examples(tk,'train')
    rng=random.Random(seed)
    schedule=[]
    for epoch in range(3):
        order=list(range(len(samples)));rng.shuffle(order)
        for j in order:
            shown=(arm=='example'or(arm=='mix'and int(digest([seed,epoch,j])[-1],16)%2==0))
            x=samples[j];idx=int(shown)
            schedule.append((x['key']+'_'+str(idx),x['views'][idx],x['code'],1.))
    batches=[schedule[i:i+3]for i in range(0,len(schedule),3)]
    xs=l.tokenize(tk,batches)
    assert len(xs)==84 and max(len(a)for row in xs for _,q,a,_ in row)<=CAP
    return xs,dict(n=len(samples),labels=digest([(k.split('_')[0],a)for k,_,a,_ in schedule]),
        examples=digest([(x['key'],x['neighbor'],x['docs'])for x in samples]),inputs=digest(xs),
        shown=sum(z[0].endswith('_1')for z in schedule),stats=l.summarize(xs),
        mean_coverage=sum(x['coverage']for x in samples)/len(samples))
def parse(tk,ids):
    import cxlearn938 as l
    assert 0<len(ids)<=CAP and (ids[-1]==tk.eos_token_id or len(ids)==CAP)and tk.eos_token_id not in ids[:-1]
    text=l.c.decoded(tk,ids[:-1]if ids[-1]==tk.eos_token_id else ids).strip()
    match=re.search(r'\x60{3}(?:python|py)?[ \t]*\r?\n(.*?)\x60{3}',text,re.S|re.I)
    if match:return match.group(1).strip()
    return text
