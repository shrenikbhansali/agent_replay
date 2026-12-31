"""Make document groups and split with only coverage masks and text keys."""
from collections import defaultdict,Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib,json,os,unicodedata
from rank2.mt_stage import ROOT,DATA,sha
from rank2.mt_screen import MT,STAGE,checkstage,mask,save
from rank2.mt_secondary import SCREEN

SECOND=ROOT/'rank2/evidence/mt_secondary.json'
CORPUS=json.loads(STAGE.read_text())
EXTRA=json.loads(SCREEN.read_text())
CHECK=json.loads(SECOND.read_text())
assert sha(STAGE)==EXTRA['stage'] and sha(SCREEN)==CHECK['source']
LOC=MT/CORPUS['job']
SALT='acl-ranking-mt-split-0'
MISS='[No translation supplied]'
def hid(s):
    return hashlib.sha256(s.encode()).hexdigest()
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def path(f):
    if f in CORPUS['inventory']:
        p=LOC/f
        want=CORPUS['inventory'][f]['sha']
    elif f in EXTRA['extra']:
        p=MT/EXTRA['job']/f
        want=EXTRA['extra'][f]
    else:
        p=MT/CHECK['job']/f
        want=CHECK['extra']['files'][f]
    assert sha(p)==want
    return p
def lines(p,n):
    with p.open(encoding='utf-8') as reader:
        a=[line.rstrip('\r\n') for line in reader]
    assert len(a)==n,(p,n,len(a))
    return a

@dataclass(frozen=True)
class Row:
    i:int
    source:str
    doc:str
    domain:str
    blank:bool
    duplicates:int

@dataclass
class Panel:
    year:str
    lp:str
    key:str
    unit:str
    n:int
    sys:list
    human:list
    rows:list
    attr:dict
    def met(self,name):
        return path(f'{self.year}/metric-scores/{self.lp}/{name}.seg.score')

def make(key):
    a=CHECK['panels'][key]
    year,f=key.split('/');lp,unit=f.split('.')[:2]; unit=unit.split('-')[0]
    n=EXTRA['panels'][key]['rows']
    systems=list(a['systems'])
    outliers=['MSLC'] if year=='wmt24' and unit=='mqm' else []
    if year=='wmt25' and lp=='en-mas_KE':
        outliers+=['Llama-4-Maverick','Qwen3-235B']
    sys=[s for s in systems if s not in outliers]
    assert not any(s.startswith('ref') or s=='synthetic_ref' for s in sys)
    sources=lines(path(f'{year}/sources/{lp}.txt'),n)
    docs=lines(path(f'{year}/documents/{lp}.docs'),n)
    texts={s:lines(path(f'{year}/system-outputs/{lp}/{s}.txt'),n) for s in sys}
    human=[path(f'{year}/human-scores/{f}')]
    if 'human1' in f:human.append(path(f'{year}/human-scores/'+f.replace('human1','human2')))
    rated=[mask(p,n) for p in human]
    count=Counter();rows=[]
    for i,(src,doc) in enumerate(zip(sources,docs)):
        dom,did=doc.split()
        if dom=='canary' or did=='canary':
            count['canary']+=1;continue
        if not all(v[s][i] for v in rated for s in sys):
            count['norating']+=1;continue
        if year=='wmt25':
            assert did.startswith(lp+'_#_')
            did=did[len(lp)+3:]
        d='|'.join([year,lp.split('-')[0],dom,did])
        vals=[texts[s][i] for s in sys]
        if not norm(src) or MISS in vals or src==MISS:
            count['null']+=1;continue
        rows.append(Row(i,hid(norm(src)),hid(d),dom,any(not v.strip() for v in vals),
                        len(vals)-len(set(vals))))
        count['eligible']+=1
    assert count['eligible']+count['null']==a['eligible'],key
    return Panel(year,lp,key,unit,n,sys,human,rows,dict(count))
def groups(panels):
    parent={};rep={}
    def find(key):
        parent.setdefault(key,key)
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key
    for panel in panels:
        for r in panel.rows:
            a,b=sorted((find(r.doc),find(rep.setdefault(r.source,r.doc))))
            parent[b]=a
    return {k:find(k) for k in parent}
def split(panels,g):
    fordev={g[r.doc] for p in panels if p.year=='wmt23' for r in p.rows}
    def part(p,r):
        v=g[r.doc]
        if p.year=='wmt23':return 'dev'
        if v in fordev:return 'overlap'
        return 'select' if hid(SALT+v)[0]<'8' else 'assess'
    return {(p.key,r.i):part(p,r) for p in panels for r in p.rows}
def record(panels,g,s):
    result={};slots=0
    for p in panels:
        stats=dict(width=len(p.sys),systems=p.sys,exclusions=p.attr,
            blank=sum(r.blank for r in p.rows),duplicates=sum(r.duplicates for r in p.rows))
        for part in ('dev','select','assess','overlap'):
            a=[r for r in p.rows if s[p.key,r.i]==part]
            if not a:continue
            c=Counter(g[r.doc] for r in a)
            stats[part]=dict(n=len(a),components=len(c),docs=len({r.doc for r in a}),
                domains=Counter(r.domain for r in a),largest=max(c.values()),
                effective=round(len(a)**2/sum(k*k for k in c.values()),3),
                fingerprint=hid(repr([(r.i,g[r.doc]) for r in a])))
            slots+=len(a)*len(p.sys)
        result[p.key]=stats
    return dict(job=os.environ['SLURM_JOB_ID'],salt=SALT,panels=result,source=sha(SECOND),
        code=sha(Path(__file__)),docs=len(g),components=len(set(g.values())),slots=slots)
def check():
    panels=[make(name) for name in sorted(CHECK['panels'])]
    g=groups(panels);s=split(panels,g)
    bykey=defaultdict(set)
    for p in panels:
        for r in p.rows:
            if s[p.key,r.i]!='overlap':
                for k in (r.source,r.doc,g[r.doc]):bykey[k].add(s[p.key,r.i])
    assert all(len(x)==1 for x in bykey.values())
    return panels,g,s
if __name__=='__main__':
    a=record(*check())
    for k,p in a['panels'].items():
        print(k,p['width'],p['blank'],p['duplicates'],
            ' '.join(f"{t} {p[t]['n']}/{p[t]['components']}/{p[t]['largest']}" for t in ('dev','select','assess','overlap') if t in p))
    print(a['docs'],a['components'],a['slots'])
    save(Path(os.environ['RANK_PRIVATE'])/'mt_enroll.json',a)
