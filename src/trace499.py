"""Inventory authors' TRACE release. Only opens explicitly named training members."""
from pathlib import Path
import hashlib, zipfile, json, os, collections, re, statistics, unicodedata, sys
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/cl-data/trace499/release.download'
HASH='11152d50f8a093b1fc9c6c924ec207915d173b9e2d715396ec8f8a837e2668a8'
TASKS=('C-STANCE','FOMC','MeetingBank','Py150','ScienceQA','NumGLUE-cm','NumGLUE-ds','20Minuten')
OUT=ROOT/'results/program/499'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def hx(d):
    return hashlib.sha256(json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def put(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    z=json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    with f.open('xb')as o:o.write(z)
    return hashlib.sha256(z).hexdigest()
def norm(p):return ' '.join(unicodedata.normalize('NFKC',p).lower().split())
def member(version,t):
    assert version in ('500','1000','5000','Reasoning') and t in TASKS+('Lima',)
    return f'TRACE-Benchmark/LLM-CL-Benchmark_{version}/{t}/train.json'
def read(z,v,t):
    k=member(v,t);info=z.getinfo(k)
    assert info.file_size<200_000_000
    block=z.read(info)
    rows=json.loads(block)
    assert all(isinstance(x['prompt'],str) and isinstance(x['answer'],str)for x in rows)
    return rows,hashlib.sha256(block).hexdigest()
def inventory():
    assert sha(SRC)==HASH
    report={'id':HASH,'src':sha(Path(__file__)),'versions':{}}
    counts=collections.Counter();previous={};cross={}
    with zipfile.ZipFile(SRC)as z:
        for v in ('5000','1000','500','Reasoning'):
            detail=report['versions'][v]={}
            for t in TASKS+('Lima',):
                if member(v,t)not in z.namelist():continue
                rows,h=read(z,v,t)
                ps=collections.defaultdict(set)
                for x in rows:ps[norm(x['prompt'])].add(x['answer'])
                k=list(ps);n=len(rows)
                def lengths(a):
                    s=sorted(len(x[a])for x in rows)
                    return [s[int((n-1)*p)]for p in (0,.5,.95,1)]
                detail[t]=dict(sha256=h,rows=n,distinct=len(set(x['prompt']for x in rows)),
                   normalized=len(ps),ambiguous=sum(len(a)>1 for a in ps.values()),empty=sum(not norm(x['prompt']) or not x['answer'].strip()for x in rows),
                   prompt_chars=lengths('prompt'),response_chars=lengths('answer'),
                   overlap5000=len(previous.get(t,set()).intersection(ps)))
                if v=='5000':
                    previous[t]=set(k)
                    for u in previous:
                        if t!=u and (a:=len(previous[u]&previous[t])):cross[t+' '+u]=a
                print(v,t,n,len(ps),detail[t]['ambiguous'],detail[t]['empty'],detail[t]['overlap5000'])
    report['cross5000']=cross
    print('cross',cross)
    print(put(OUT/'inventory.json',report))
if __name__=='__main__':
    os.umask(0o077)
    inventory()
