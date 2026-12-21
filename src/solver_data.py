"""GSM8K development protocol. Predictions for a given split can be generated without opening labels."""
import hashlib,json,re,sys
from pathlib import Path
from collections import Counter
from solver_tools import numeric
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/cl-code/openai--grade-school-math/grade_school_math/data'
OUT=ROOT/'results'/'skills'/'solver'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def hashid(s):return hashlib.sha256(str(s).encode()).hexdigest()
def write(f,t):
    b=json.dumps(t,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()+b'\n'
    if f.is_file():assert f.read_bytes()==b
    else:f.write_bytes(b)
    return sha(f)
def read(f):return json.loads(f.read_text())
def path(split,name):
    assert re.fullmatch('[a-z0-9_]+',split)
    return OUT/f'{split}_{name}.json'
SENSITIVE=re.compile(r'\b(?:guns?|gunshots?|firearms?|rifles?|pistols?|ammo|bullets?|shoot(?:ers?|ing|s)?|weapon\w*|artillery|cannons?|swords?|knives|knife|arrows?|bomb\w*|grenade\w*|kill\w*|murder\w*|suicid\w*|combat|assault\w*|war|hunts?|hunting|shotgun\w*|missiles?|archery|explos\w*|dynamite|poison\w*|doses?|dosages?|medicine|bacteri\w*|virus\w*|pathogen\w*|vaccine\w*|cells?|robb\w*|crime\w*|blood|alcohol|cigarettes?|sex\w*|nude\w*|drugs?|marijuana|heroin|cocaine|hack\w*|password\w*)\b',re.I)
def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    f=SRC/'train.jsonl'
    rows={};skips=Counter();y={};seen=set()
    for i,line in enumerate(f.open()):
        row=json.loads(line)
        g=row['question'].strip()
        a=row['answer']
        if SENSITIVE.search(g)or SENSITIVE.search(a):skips['topic']+=1;continue
        if len(g)>900:skips['length']+=1;continue
        norm=' '.join(g.lower().split())
        if norm in seen:skips['repeat']+=1;continue
        seen.add(norm)
        try:v=str(numeric(a.split('####')[-1]))
        except ValueError:skips['format']+=1;continue
        uid=f'g{i:05d}'
        rows[uid]=g
        y[uid]=v
    print('train',f.name,sha(f),len(rows),skips)
    rng=sorted(rows,key=lambda k:hashid('study245|'+k))
    assert len(rows)>=6000
    record=dict(file=f.name,source=sha(f),skips=dict(skips),n=len(rows),groups={})
    for name,s,t in [('pilot',0,384),('dev',384,1408),('init',1408,2176),('learn',2176,len(rows))]:
        ids=rng[s:t]
        q=write(path(name,'tasks'),{k:rows[k]for k in ids})
        z=write(path(name,'keys'),{k:y[k]for k in ids})
        record['groups'][name]=dict(size=len(ids),questions=q,labels=z)
        print(name,s,t,len(ids),q)
    write(OUT/'split245.json',record)
if __name__=='__main__':prepare()

