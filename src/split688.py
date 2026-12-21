"""Make disjoint demonstration and query tapes from the native SGD training files."""
import sqlite3,os,sys,time,functools,collections,itertools
import dialog687 as raw
from dialog687 import ROOT,Path,hx,sha,put,load,norm
OUT=ROOT/'results/program/688'
DOC=ROOT/'notes/688_pre.md'
CERT=raw.OUT/'census.json'
LOCK=OUT/'verified.json'
SEED=10688
def pins():
    z=load(CERT);assert z['pins']==raw.pins()and all(z['result']['match'].values())
    return dict(census=sha(CERT),spec=sha(DOC),code=sha(Path(__file__)))
def gather():
    subjects=raw.projection()['1'];assert len(set(subjects))==8
    dialogs=[d for d in raw.dialogues()if len(d['services'])==1 and d['services'][0].lower()in subjects]
    assert len(dialogs)==2041
    counts=collections.Counter();by=collections.defaultdict(list);questions=set();openers=set()
    for d in sorted(dialogs,key=lambda d:hx([SEED,'dialogue',d['dialogue_id']])):
        [idn]=d['services'];s=idn.lower()
        events=list(raw.calls(d));assert events and events[0]['first']and all(e['unique']for e in events)
        first=norm(events[0]['prefix'][0][1])
        uniq=set(map(raw.key,events));assert len(uniq)==len(events)
        if first in openers or uniq&questions:
            counts[s]+=1;continue
        openers.add(first);questions.update(uniq)
        by[s].append(events)
    n=min(32,min(map(len,by.values()))-24)
    assert n>0
    return by,n,counts
def registry(s):
    schema=raw.schema()[s];fs=[]
    for m in schema['intents']:
        fs.append(dict(name=m['name'],required=sorted(m['required_slots']),optional=sorted(m['optional_slots']),description=m['description']))
    assert len(fs)==len({f['name']for f in fs})
    return sorted(fs,key=lambda f:f['name'])
def convert(events,split):
    rows=[]
    for e in events:
        assert not e['unknown']and not e['extra']
        assert all(type(z)==str for z in e['parameters'].values())
        d=hx(['SGD trainer',e['id']])
        row=dict(key=hx([d,e['turn']]),dialogue=d,turn=e['turn'],first=e['first'],text=[list(p)for p in e['prefix']])
        assert row['text'][-1][0]=='USER' and row['turn']==len(row['text'])
        target=dict(method=e['method'],args=e['parameters'])
        if split=='fit':row.update(target)
        elif split=='truth':row=dict(key=row['key'],source=e['source'],gap=e['required'],**target)
        else:assert split=='public'
        rows.append(row)
    return rows
def payload():
    by,n,skips=gather();table={};counts={};payloads={}
    for s,g in sorted(by.items()):
        fit=sum(g[:24],[]);read=sum(g[24:24+n],[])
        assert set(map(raw.key,fit)).isdisjoint(map(raw.key,read))
        types={hx([r['method'],r['parameters']])for r in fit}
        payloads['schema/'+s]=registry(s)
        payloads['fit/'+s]=convert(fit,'fit')
        payloads['public/'+s]=convert(read,'public')
        payloads['truth/'+s]=convert(read,'truth')
        methods=collections.Counter(x['method']for x in fit)
        winner=sorted(methods,key=lambda k:(-methods[k],k))[0]
        counts[s]=dict(skipped=skips[s],reserved=len(g)-24-n,fit=len(fit),query=len(read),
             declarations=len(registry(s)),methods=sorted(methods),method_count=dict(methods),
             repeated=sum(hx([r['method'],r['parameters']])in types for r in read),
             gap_fit=sum(bool(x['required'])for x in fit),gap_read=sum(bool(x['required'])for x in read),
             majority=sum(x['method']==winner for x in read))
        for r in fit+read:
            assert r['id']not in table or table[r['id']]==s
            table[r['id']]=s
    assert len(table)==8*(24+n)
    def ids(split,k):return [r[k]for s in by for r in payloads[split+'/'+s]]
    assert ids('public','key')==ids('truth','key')
    assert not set(ids('fit','key'))&set(ids('public','key'))
    assert not set(ids('fit','dialogue'))&set(ids('public','dialogue'))
    return payloads,dict(services=raw.projection(),n=n,counts=counts)
def fetch(split,s):
    assert split in ('fit','public','schema','truth')
    proof=load(LOCK);u=split+'/'+s
    assert u in proof['files']
    p=OUT/(u+'.json');r=load(p)
    assert hx(r)==sha(p)==proof['files'][u]
    return r
def main(mode):
    sig=pins();files,info=payload()
    assert pins()==sig
    if mode=='build':
        print(put(OUT/'manifest.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,**info,
                  files={k:put(OUT/(k+'.json'),v)for k,v in files.items()})))
    else:
        assert mode=='verify'
        p=OUT/'manifest.json';z=load(p)
        assert z['pins']==sig and all(z[k]==v for k,v in info.items())
        assert {k:hx(v)for k,v in files.items()}==z['files']
        for k,v in files.items():
            q=OUT/(k+'.json');assert sha(q)==hx(v)and load(q)==v
        print('verified',put(LOCK,dict(z,manifest=sha(p),grade=os.environ['SLURM_JOB_ID'])))
        for key,rows in files.items():assert fetch(*key.split('/'))==rows
    print('read',info['n'],info['counts'])
if __name__=='__main__':
    os.umask(0o077);main(*sys.argv[1:])
