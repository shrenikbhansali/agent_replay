"""Project four APOLLO calls to public queries, schemas and anonymized profile rows."""
from pathlib import Path
from collections import defaultdict,Counter
from cl_delta import fp,sha,ROOT
import unicodedata,json,re,ast
SOURCE=ROOT/'external/cl-code/zhiyuanc2001--APOLLO/bench'
BENCH=SOURCE/'task_data/task_tool8_turn4.json'
SRC='1c4f59886391f68065cb935ae7db4d184b019c44f7d4ec08028f006eb5191481'
FEED=ROOT/'results/cl/tool_feed'
INVENTORY=FEED/'inventory.json'
TOOLS=('order_beverage','book_movie_ticket','book_hotel','book_flight')
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold()if c.isalnum())
def readschema(k):
    path=SOURCE/'tools'/(k+'.py')
    node,=[n for n in ast.walk(ast.parse(path.read_text()))if isinstance(n,ast.FunctionDef)and n.name=='get_info']
    expr,=[n for n in node.body if isinstance(n,ast.Return)]
    doc=ast.literal_eval(expr.value)['function']
    assert doc['name']==k
    p=doc['parameters'];args=p['required']
    assert set(args)==set(p['properties'])and args[0].endswith('_id')
    opts=[p['properties'][v]['enum']for v in args[1:]]
    return dict(fields=args,options=opts,sha=sha(path))
def build():
    assert sha(BENCH)==SRC
    corpus=json.loads(BENCH.read_text())
    schema={k:readschema(k)for k in TOOLS}
    rows=defaultdict(dict);queries={k:{}for k in TOOLS};counts=Counter();skips=Counter()
    values=r'(?i)\b(?:regular|normal|ice|sugar|iced|sweet|sweetened|temperature|paypal|apple|credit|card|payment|insurance|insured|coverage|insure|imax|standard)\b'
    for parts in corpus.values():
        for task in parts:
            v=task['label'][-1]
            k=v['name']
            if k not in TOOLS:continue
            info=schema[k];args=v['arguments'];who=task['user']
            assert set(args)==set(info['fields'])
            target=tuple(args[f]for f in info['fields'][1:])
            assert all(t in item for t,item in zip(target,info['options']))
            assert rows[who].setdefault(k,target)==target
            counts[k]+=1
            if task['query_type']!='reactive':continue
            x=task['query'].strip()
            if not x or len(x)>300 or re.search(r'[\r\n{}]',x):skips['format']+=1;continue
            if re.search(values,x):skips['mentioned']+=1;continue
            queries[k].setdefault(norm(x),x)
    allq=set();out={}
    for k,b in queries.items():
        clean=[]
        for key,v in sorted(b.items()):
            if key in allq:skips['duplicate']+=1;continue
            if any(re.search(r'(?i)\b'+re.escape(t)+r'\b',v)for t in rows):skips['name']+=1;continue
            allq.add(key);clean.append(v)
        out[k]=clean
    assert len(rows)==20 and all(set(rec)==set(TOOLS)for rec in rows.values())
    profiles=[{k:list(user[k])for k in TOOLS}for user in sorted(rows.values(),key=fp)]
    return dict(origin=SRC,schema=schema,text=out,profiles=profiles),counts,skips
if __name__=='__main__':
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    a,c,s=build()
    print('calls',c,'exclusions',s)
    prof=a['profiles']
    for k,x in a['text'].items():
        print(k,'questions',len(x),'bundle frequencies',sorted(Counter(tuple(r[k])for r in prof).values()))
    cost=np.array([[sum(i[t]==j[t]for t in TOOLS)for j in prof]for i in prof])
    print('best matches with no overlap',20-np.count_nonzero(cost[linear_sum_assignment(cost)]),
          'row support',(cost==0).sum(1).tolist())
    FEED.mkdir(exist_ok=True,parents=True)
    if INVENTORY.is_file():assert json.loads(INVENTORY.read_text())==a
    else:INVENTORY.write_text(json.dumps(a,indent=1,ensure_ascii=False))
    print('inventory',sha(INVENTORY),fp(a))
