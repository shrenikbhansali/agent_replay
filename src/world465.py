"""Synthetic two-relation worlds for testing agent skill transfer. No borrowed questions or table contents."""
from pathlib import Path
import hashlib,json,random,sqlite3,os
from dataclasses import dataclass
from typing import NamedTuple
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/program/465'
PUB=OUT/'questions.json'
REF=OUT/'reference.json'
PLAN=ROOT/'notes/465_pre.md'
WORLDS=32
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,z):
    p.parent.mkdir(exist_ok=True,parents=True)
    s=(json.dumps(z,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
    if p.exists():assert p.read_bytes()==s,p
    else:
        with p.open('xb')as f:f.write(s)
    return sha(p)
def h(s):return hashlib.sha256(('465|'+str(s)).encode()).hexdigest()
@dataclass(frozen=True)
class Domain:
    entity:str
    event:str
    value:str
    site:str
    T:int
    day:int
    tag:str
    mark:str
    @property
    def a(self):return self.entity+'s'
    @property
    def b(self):return self.event+('es' if self.event.endswith('ch') else 's')
    @property
    def key(self):return self.entity+'_id'
    @property
    def k2(self):return self.event+'_id'
    @property
    def fields(self):
        n='number'
        return dict(tables=[[self.a,[[self.key,n],['target',n],['exempt',n]]],
               [self.b,[[self.k2,n],[self.key,n],['day_no',n],['class_code','text'],[self.site+'_code','text'],[self.value,n],['verified',n]]]],
           fks=[[self.b+'.'+self.key,self.a+'.'+self.key]])
    def intro(self):
        return (f'All fields are non-null. verified and exempt are binary (1 means yes). '
           f'Days are numbered in time order. Each {self.entity} has at most one {self.event} per day. '
           'A class or '+self.site+' is identified by its code.')
EVAL=[Domain('team','game','points','venue',4,6,'A','B'),
      Domain('depot','shipment','units','route',6,5,'C','A'),
      Domain('lab','test','marks','device',5,7,'B','C'),
      Domain('farm','harvest','crates','plot',7,4,'A','C')]
# Distinct experience spaces reserved for subsequent demonstrations and procedures.
SUPPORT=[Domain('shop','sale','items','register',5,5,'C','B'),
         Domain('plant','batch','units','line',6,6,'B','A'),
         Domain('club','tournament','wins','ground',7,7,'C','A'),
         Domain('fleet','trip','miles','zone',4,4,'B','C'),
         Domain('studio','session','minutes','room',7,5,'B','A'),
         Domain('park','visit','guests','gate',5,4,'A','B'),
         Domain('school','lesson','pupils','building',6,7,'A','C'),
         Domain('station','reading','watts','sensor',4,6,'C','B')]
class Item(NamedTuple):
    eid:int
    key:int
    day:int
    cat:str
    site:str
    value:int
    verified:int
class Subject(NamedTuple):
    key:int
    target:int
    exempt:int
    history:list
def world(d,w):
    assert 0<=w<WORLDS
    rng=random.Random(h(d.entity+'|'+str(w)))
    ids=rng.sample(range(11,96),rng.randint(7,13))
    rows=[]
    serial=241
    for i,k in enumerate(ids):
        target=d.T+rng.choice([-2,-1,0,1,2])
        ex=int(rng.random()<.3)
        # Include zero, one and many observations. Distinct days may be recorded out of order.
        n=(i if i<3 else rng.randrange(7))
        days=rng.sample(range(1,11),n)
        events=[]
        for day in days:
            events.append(Item(serial,k,day,rng.choice('ABC'),rng.choice('RST'),rng.randrange(0,2*d.T+1),int(rng.random()<.58)))
            serial+=rng.randint(1,5)
        rows.append(Subject(k,target,ex,events))
    return rows
def make_db(d,rows):
    c=sqlite3.connect(':memory:')
    c.execute('PRAGMA trusted_schema=OFF')
    c.execute('PRAGMA foreign_keys=ON')
    c.execute(f'CREATE TABLE {d.a}({d.key} INTEGER PRIMARY KEY, target INTEGER NOT NULL, exempt INTEGER NOT NULL CHECK(exempt IN (0,1)))')
    c.execute(f'CREATE TABLE {d.b}({d.k2} INTEGER PRIMARY KEY,{d.key} INTEGER NOT NULL REFERENCES {d.a}({d.key}),day_no INTEGER NOT NULL,class_code TEXT NOT NULL,{d.site}_code TEXT NOT NULL,{d.value} INTEGER NOT NULL,verified INTEGER NOT NULL CHECK(verified IN (0,1)),UNIQUE({d.key},day_no))')
    c.executemany(f'INSERT INTO {d.a} VALUES(?,?,?)',[(x.key,x.target,x.exempt)for x in rows])
    c.executemany(f'INSERT INTO {d.b} VALUES(?,?,?,?,?,?,?)',[list(e)for x in rows for e in x.history])
    assert c.execute('PRAGMA foreign_key_check').fetchall()==[]
    c.commit();c.execute('PRAGMA query_only=ON')
    return c
def answer(d,i,s,rows):
    from oracle465 import qualifies
    return sorted(x.key for x in rows if qualifies(d,i,s,x))
def base(d,question):
    from drafts import asks
    return list(asks(question,**d.fields))[1].replace('\nQuestion:','\n'+d.intro()+'\nQuestion:')
def taxonomy(i):return ('quantification','negation','time','aggregation','binding','exceptions')[i//5]
def index(d,i):
    return h(f'{d.entity}|{i}')
def orientation(d,i):
    # Complement across alternating domains, counterbalanced within all thirty patterns.
    pos=(EVAL+SUPPORT).index(d)
    return (pos+int(h(i),16))%2
