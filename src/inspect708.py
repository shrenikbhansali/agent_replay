"""Eligibility of the four original training batches for textual tool invocation."""
import sqlite3,sys,os,re,unicodedata,json,hashlib,collections,functools
from pathlib import Path
import replay707 as src
from replay707 import BASE,ROOT,hx,put,sha,write
OUT=ROOT/'results/program/708'
DOC=ROOT/'notes/708_pre.md'
CERT=src.OUT/'verified.json'
TARGET='ft_datasets/tool_data_batches.json'
DATA=BASE/TARGET
def pins():
    p=json.loads(CERT.read_bytes())
    assert p['origin']==src.ORIGIN and p['code']==sha(Path(src.__file__))
    data=DATA.read_bytes()
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==p['files'][TARGET]
    return dict(code=sha(Path(__file__)),release=sha(CERT),spec=sha(DOC),data=sha(DATA))
def reject(x):raise ValueError(str(x))
def check(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError('duplicated')
    return d
def payload(s):
    x=json.loads(s,object_pairs_hook=check,parse_constant=reject)
    json.dumps(x,allow_nan=False,ensure_ascii=False).encode()
    if type(x)!=dict:raise TypeError(type(x).__name__)
    return x
def normal(s):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFKC',s).casefold()))
def dump(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def call(e):return e['action']+' '+dump(e['args'])
def gather():
    data=json.loads(DATA.read_bytes());raw=collections.defaultdict(list)
    tally=collections.Counter();catalog={};meta=collections.defaultdict(set)
    for i in range(4):
        for idn,row in enumerate(data['batch_'+str(i)]):
            action=row['action'];q=row['query'];s=row['action_input']
            assert type(s)==type(q)==type(action)==str and q.strip()and action==action.strip()
            assert not re.search(r'[\n\r{<>]',action)
            tally['n']+=1
            tally['singleton']+=int(row['API_name_list']==[action])
            tally['name_in_query']+=int(action.casefold()in q.casefold())
            meta[action].add(hx(row['api_descriptions']))
            assert catalog.setdefault(action,i)==i
            k=normal(q)
            try:x=payload(s)
            except ValueError:tally['bad_json']+=1;x=None
            except TypeError as err:tally['bad_'+str(err)]+=1;x=None
            if x is not None:
                tally['good']+=1
                if not x:tally['empty']+=1
                if any(type(v)!=str for v in x.values()):tally['not_all_string']+=1
            raw[k].append(dict(key=hx([i,idn]),at=i,action=action,q=q,args=x,idx=idn))
    tally['groups']=len(raw)
    tally['actions']=len(catalog)
    tally['metadata_multiple']=sum(len(v)>1 for v in meta.values())
    kept=[]
    for k,v in raw.items():
        tally['cross_group']+=int(len({r['at']for r in v})>1)
        tally['conflict_action']+=int(len({r['action']for r in v})>1)
        if not k or any(r['args']is None for r in v):tally['ineligible']+=len(v);continue
        if len({call(x)for x in v})!=1:
            tally['ambiguous']+=len(v);continue
        kept.append(v[0]);tally['collapse']+=len(v)-1
    kept.sort(key=lambda e:(e['at'],e['idx']))
    tally['kept']=len(kept)
    assert tally['ineligible']+tally['ambiguous']+tally['collapse']+len(kept)==tally['n']==6770
    assert len(catalog)==50
    return kept,catalog,tally
def subtable(rows,catalog):
    res=[]
    for key,i in sorted(catalog.items(),key=lambda p:(p[1],p[0])):
        r=[e for e in rows if e['action']==key]
        c=collections.Counter(call(e)for e in r)
        res.append(dict(at=i,api=hx(key),n=len(r),empty=sum(not e['args']for e in r),tokens=len(normal(key).split()),
            distinct=len(c),most=max(c.values(),default=0),maxq=max([len(x['q'])for x in r]or[0]),
            maxa=max([len(call(x))for x in r]or[0]),name_in_query=sum(normal(key) in normal(x['q'])for x in r)))
    return res
def main():
    proof=pins()
    r,cat,tally=gather();p=subtable(r,cat)
    print('counts',dict(tally),'n',min(e['n']for e in p),max(e['n']for e in p),flush=True)
    print('max q,a',max(e['maxq']for e in p),max(e['maxa']for e in p),'simple',sum(t['distinct']==1 for t in p),sum(t['most']for t in p),flush=True)
    OUT.mkdir(exist_ok=False,parents=True)
    h=write(OUT/'names.csv',p)
    print('verified',put(OUT/'verified.json',dict(pins=proof,job=os.environ['SLURM_JOB_ID'],data=hx(r),ids=hx(cat),counts=dict(tally),table=h)))
if __name__=='__main__':os.umask(0o077);main()
