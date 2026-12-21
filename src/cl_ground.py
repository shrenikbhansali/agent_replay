"""A service chooses a transient handle for one of four pieces of past evidence."""
from cl_delta import ROOT,fp,sha,roll
import gzip,json
from functools import lru_cache
from itertools import permutations,product
import numpy as np

DIR=ROOT/'results/cl/ground_feed'
SEEDS=(301,337,373)
PARTS=('learn','update','practice','test')
QUOTA=(192,96,96,86)
LABELS=tuple(' '+c for c in 'ABCD')
STAGES=('pretrained','learn','shortcut','first','random','twice','fixed','joint','votes','guess','replay','twicefixed','twicejoint')
PARENT={'first':'learn','random':'learn','twice':'shortcut','fixed':'first','joint':'first',
        'votes':'first','guess':'first','replay':'first','twicefixed':'twice','twicejoint':'twice'}
PICK={'first':'ordered','twice':'ordered','random':'permuted','replay':'permuted'}
CHECK=DIR/'proof.json'
TUPLES=list(permutations(range(4)))

def fetch(p):return json.loads(p.read_text())
def put(p,o):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('wb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=3)as w:
        w.write(json.dumps(o,separators=(',',':'),ensure_ascii=False).encode())
    return sha(p)
def get(p):
    with gzip.open(p,'rt',encoding='utf-8')as f:return json.load(f)
def path(s,k):return DIR/str(s)/(k+'.json.gz')
def stream(stage):
    if stage in ('learn','shortcut'):return stage
    if stage=='pretrained':return None
    return PICK.get(stage,'practice')
def runid(m,s,k):return f'ground_{m}_{s}_{k}'
def locate(m,s,k):
    p,=ROOT.glob('runs/'+runid(m,s,k)+'_*/complete.json')
    return p.parent
def read(s,name):
    assert name in ('learn','shortcut','ordered','permuted','practice','held','dolphin','blank')
    meta=fetch(CHECK)[str(s)][name]
    f=path(s,name);assert sha(f)==meta['sha']
    data=get(f)
    assert fp(data)==meta['fp']
    return data
def display(query,texts,order,letters):
    assert sorted(order)==sorted(letters)==list(range(4))
    suffix='\n'.join('['+LABELS[a].strip()+'] '+texts[j]for j,a in zip(order,letters))
    return ('Find one past conversation that helps answer this request. Return its letter only.'
        '\nRequest: '+query+'\nSearch results:\n'+suffix+'\nLetter:')
def emit(query,texts,index,part,order,letters,answer=-1):
    # label[i] is the handle needed to open canonical item i.
    lab=[letters[order.index(i)]for i in range(4)]
    return [display(query,texts,order,letters),lab[answer]if answer>=0 else -1,index,part,'live',order,letters,lab]
def clean(x):return ' '.join(x.split())
def layout(s,tag,index,repeat):
    return list(roll('206 layout',s,tag,index,repeat).choice(TUPLES))
@lru_cache(None)
def assignments(s,tag):
    n={'held':86,'dolphin':600}[tag]
    rng=roll('206 display layout balance',s,tag)
    ids=TUPLES*(n//24)+rng.sample(TUPLES,n%24)
    rng.shuffle(ids)
    return tuple(ids)
def rotations(s,tag,index,query,texts,repeat,sorted_order=False):
    order=list(range(4))if sorted_order else layout(s,tag+' session',index,repeat)
    # A permuted assignment of handles to physical slots is fixed within a quartet.
    letters=list(assignments(s,tag)[index])if tag in ('held','dolphin')else layout(s,tag+' letters',index,repeat)
    for r in range(4):
        seq=order[r:]+order[:r]
        yield emit(query,texts,index,tag,seq,letters)
def blank_cases():
    return [emit('', ['', '', '', ''],j,'blank',list(range(4)),list(layout))
            for j,layout in enumerate(TUPLES)]
