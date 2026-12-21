"""High-level natural language only. No human step annotations, plans or evaluation games."""
import sqlite3,os,sys,re,time,collections,zipfile,unicodedata
import timeline547 as panel
import rooms509 as source
import procedure519 as policy
from timeline547 import home,ROOT,Path,sha,hx,put,json
from trace499 import norm
OUT=ROOT/'results/program/589'
DOC=ROOT/'notes/589_pre.md'
LOCK=OUT/'verified.json'
PREFIX='Your task is to: '
def load(p):return json.loads(p.read_text())
def pins():
    files=[DOC,Path(__file__),source.TASK,source.GAME,home.PROOF,home.FILE,panel.FILE,policy.PUBLIC,Path(policy.__file__),
           Path(home.__file__),Path(source.__file__),Path(panel.__file__),ROOT/'src/trace499.py']
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in files}
def cohorts():
    tab=home.panels()
    part=dict(warm=tab['bank'],acquire=panel.requests('home'),probe=panel.requests('home','probe'))
    assert [len(x)for x in part.values()]==[120,576,120]
    union=sum(part.values(),[])
    assert len(union)==len(set(union))==816
    assert set(part['acquire']+part['probe'])<=set(tab['development'])
    for k in union:source.parts(k)
    return part
def grammar(text):
    assert text.startswith('grammar ::')
    p=list(re.finditer(r'"task"\s*:\s*',text));assert len(p)==1
    a=p[0].end();obj,b=json.JSONDecoder().raw_decode(text,a)
    [x]=obj
    assert set(x)=={'rhs'} and x['rhs'].startswith(PREFIX)
    q=x['rhs'][len(PREFIX):].strip()
    assert q
    return q,a,b
def instructions(tasks,k):
    source.parts(k)
    raw=tasks.read(k.replace('game.tw-pddl','traj_data.json')).decode()
    head=re.search(r'"turk_annotations"\s*:\s*',raw)
    assert head
    block,_=json.JSONDecoder().raw_decode(raw,head.end())
    descriptions=[r['task_desc'].strip()for r in block['anns']]
    assert descriptions and all(descriptions)
    return descriptions
def compact(x):
    return ''.join(re.findall('[a-z0-9]+',norm(x)))
def signature(q):
    rec=policy.extract(PREFIX+q)
    assert rec['target']and rec['destination']
    return {k:rec[k]for k in ('target','destination','flag')}
def read(k,games,tasks):
    family,room=source.parts(k)
    goal=grammar(json.loads(games.read(k))['grammar'])[0]
    anns=instructions(tasks,k)
    order=sorted(range(len(anns)),key=lambda i:hx([10589,k,i]))
    return dict(id=hx(k),family=family,room=room,template=goal,annotations=anns,order=order,**signature(goal))
def human(rec,j=0):
    assert 0<=j<len(rec['annotations'])
    return rec['annotations'][rec['order'][j]]
def text(rec,v):
    if v=='T':return rec['template']
    return human(rec,int(v))
def audit(values):
    words=collections.Counter()
    lookup=collections.defaultdict(set);names=collections.Counter();match=collections.Counter()
    risk=collections.Counter();tags=collections.Counter()
    for g in values:
        q=human(g);w=compact(q)
        words[len(g['annotations'])]+=1
        for a in g['annotations']:
            lookup[norm(a)].add(norm(g['template']))
            names[norm(a)]+=1
            if re.search(r'[#{}\[\]\\\r\n]|"{3}',a):risk['grammar']+=1
            if PREFIX in a:risk['prefix']+=1
            if re.search(r'<[|/]',a):risk['chat']+=1
        at=g['target']in w;to=g['destination']in w
        match.update(obj=at,place=to,both=at and to,either=at or to,template=int(norm(g['template'])==norm(q)))
        tags[g['family']]+=1
    return dict(n=len(values),n_choices=dict(words),annotations=sum(names.values()),distinct=len(names),
         primary=len(set(norm(human(g))for g in values)),template=len(set(norm(g['template'])for g in values)),
         conflicting_text=sum(len(v)>1 for v in lookup.values()),
         conflicting_occurrences=sum(names[k]for k,v in lookup.items()if len(v)>1),
         duplicates=sum(v-1 for v in names.values()),risk=risk,compact_mentions=match,family=tags)
def familiar(a,b):
    old=lambda f:{f(g)for g in a}
    get={'template':lambda g:norm(g['template']),'primary':lambda g:norm(human(g)),
         'pair':lambda g:(g['target'],g['destination']),'intent':lambda g:(g['flag'],g['target'],g['destination']),
         'room':lambda g:g['room'],'object':lambda g:g['target'],'family':lambda g:g['family']}
    all_seen={norm(q)for g in a for q in g['annotations']}
    sets={k:old(f)for k,f in get.items()}
    return dict(**{k:sum(f(g)in sets[k]for g in b)for k,f in get.items()},
           primary_in_all=sum(norm(human(g))in all_seen for g in b),
           any_in_all=sum(any(norm(q)in all_seen for q in g['annotations'])for g in b))
def verified():
    m=load(LOCK)
    assert pins()==m['pins']and sha(OUT/'instructions.json')==m['records']
    keys=cohorts();records=load(OUT/'instructions.json')
    assert set(map(hx,sum(keys.values(),[])))==set(records)
    assert all(k==g['id']for k,g in records.items())
    return keys,records
def run():
    start=time.monotonic()
    part=cohorts();sig=pins()
    rows={};stats={};split={}
    with zipfile.ZipFile(source.GAME)as games,zipfile.ZipFile(source.TASK)as tasks:
        for name,keys in part.items():
            subset=[read(k,games,tasks)for k in keys]
            split[name]=subset
            assert len(subset)==len(set(g['id']for g in subset))
            rows.update({g['id']:g for g in subset})
            stats[name]=audit(subset)
            print('checked',name,stats[name],flush=True)
    stats['all']=audit(list(rows.values()))
    report={name:familiar(a,split['probe'])for name,a in [('warm',split['warm']),('later',split['acquire']),('all',split['warm']+split['acquire'])]}
    assert len(rows)==816 and sig==pins()
    OUT.mkdir(parents=True,exist_ok=False)
    print('done',put(LOCK,dict(pins=sig,job=os.environ['SLURM_JOB_ID'],records=put(OUT/'instructions.json',rows),
                     coverage=report,stats=stats,seconds=time.monotonic()-start)),report,stats['all'])
    assert verified()==(part,rows)
if __name__=='__main__':
    os.umask(0o077);run()
