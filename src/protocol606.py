"""Compare public agent-training protocols. No evaluation artifacts, agent imports or new episodes."""
import sqlite3,os,time,sys,json,collections,ast,re
import compare523 as b
import timeline547 as seq
from compare523 import ROOT,Path,hx,sha,put,load,tempfile
OUT=ROOT/'results/program/606'
EXT=ROOT/'external/cl-code'
ALF=EXT/'Fanzy27--Evolving-RL/src/data/alfworld/split.py'
SHOP=EXT/'Vaidurya00--SkillScaffold/benchmarks/webshop/env/webshop/prepare_data.py'
SCI=EXT/'xxyQwQ--StraTA'
PREP=SCI/'examples/sciworld/prepare_dataset.py'
TRAIN=SCI/'agentgym/agentenv-sciworld/configs/train_split.json'
ENGINE=SCI/'agentgym/agentenv-sciworld/agentenv_sciworld/environment.py'
TASKS=EXT/'allenai--ScienceWorld/scienceworld/tasks.json'
DOC=ROOT/'notes/606_pre.md'
def literals(p,name):
    items=[s for s in ast.walk(ast.parse(p.read_text()))if isinstance(s,ast.Assign)and len(s.targets)==1 and
           isinstance(s.targets[0],ast.Name)and s.targets[0].id==name]
    assert len(items)==1
    return ast.literal_eval(items[0].value)
def pins():
    files=(ALF,SHOP,PREP,TRAIN,ENGINE,TASKS,DOC,Path(__file__),seq.FILE,seq.web.PUBLIC,
           seq.home.MAN,seq.home.FILE,seq.web.SPLIT,seq.protect.RES,b.base.OUT/'science.json',b.PROOF)
    return dict(local={str(p.relative_to(ROOT)):sha(p)for p in files},seq=seq.pins(),science=b.links())
def cohorts(d):
    return dict(acquire=sum((seq.requests(d,'I',i)for i in range(1,7)),[]),panel=seq.requests(d,'probe'))
def alf():
    groups=[set(literals(ALF,'TASK_TYPES_'+str(j)))for j in [1,2]]
    assert not groups[0]&groups[1]
    allowed=groups[0]|groups[1]
    def counts(keys):
        names=[k.split('/')[2].split('-')[0]for k in keys]
        assert set(names)<=allowed and len(set(keys))==len(keys)
        return dict(n=len(keys),by_family=dict(collections.Counter(names)),four=sum(s in groups[0]for s in names),
                    two=sum(s in groups[1]for s in names))
    return {k:counts(v)for k,v in dict(all=load(seq.home.MAN)['games'],**load(seq.home.FILE)['groups'],**cohorts('home')).items()}
def web():
    priority=literals(SHOP,'groups');assert len(priority)==6
    public=load(seq.web.PUBLIC)
    assert len(public)==6571 and min(map(int,public))>=1500
    held={'beauty_health','home_decor','accessories'}
    def classify(q):
        q=q.lower()
        words=set(re.findall(r'[a-z0-9-]+',q))
        hits=[(g,[w for w in keys if w in q])for g,keys in priority if any(w in q for w in keys)]
        if not hits:return 'other',False,False
        g,x=hits[0]
        return g,not bool(words&set(x)),len(hits)>1
    def counts(keys):
        assert len(set(keys))==len(keys)
        rows=[classify(public[k])for k in keys]
        return dict(n=len(keys),hold=sum(g in held for g,_,_ in rows),categories=dict(collections.Counter(g for g,_,_ in rows)),
                    no_whole=sum(s for g,s,_ in rows),multiple=sum(m for g,s,m in rows),hold_no_whole=sum(s for g,s,m in rows if g in held))
    return {k:counts(v)for k,v in dict(all=list(public),**load(seq.web.SPLIT)['groups'],**cohorts('shop')).items()}
def science():
    config=literals(PREP,'level_to_num_tasks')
    active=set(literals(PREP,'available_levels'));excluded=set(literals(PREP,'excluded_levels'))
    assert excluded==literals(ENGINE,'exceptions')and len(active)==14 and len(config)==30
    declared={x['task_id']:x['task_name']for x in load(TASKS)}
    with tempfile.TemporaryDirectory()as loc:
        Env=b.setup(loc);w=Env(envStepLimit=30)
        try:
            assert not w.goldPathGenerated
            observed=dict(w.tasks)
            assert observed==declared
            sizes={k:int(w.get_max_variations(v))for k,v in observed.items()if k not in excluded}
        finally:w.close()
    release=[(k,i)for k,n in config.items()if k not in excluded for i in range(n)]
    installed=[(k,i)for k,n in sizes.items()for i in range(n)]
    indices=[]
    for row in load(TRAIN):
        assert set(row)=={'item_id'}and re.fullmatch('sciworld_[0-9]+',row['item_id'])
        indices.append(int(row['item_id'].split('_')[-1]))
    assert min(indices)>=0 and max(indices)<len(release)
    train=[i for i in indices if release[i][0]in active]
    trial=seq.protect.pilot();base=load(b.base.OUT/'science.json')['variations']
    assert set(base)==set(trial['science'])
    reports={}
    for label,source in [('prepared',release),('installed',installed)]:
        counts=collections.Counter();by=collections.defaultdict(collections.Counter)
        for i in train:
            if i>=len(source):counts['outside']+=1;continue
            k,j=source[i];name=observed[k]
            if name not in base:kind='not_indexed'
            elif j not in base[name]['train']:kind='not_native_train'
            elif j not in trial['science'][name]:kind='reserved_train'
            else:kind='eligible'
            counts[kind]+=1;by[k][kind]+=1
        reports[label]=dict(counts=dict(counts),levels={k:dict(v)for k,v in by.items()})
    return dict(all=len(indices),unique=len(set(indices)),selected=len(train),unique_selected=len(set(train)),versions=reports,
                expected=config,actual=sizes,order_same=[k for k in config if k not in excluded]==list(sizes),
                preserved=sum(i<len(installed)and release[i]==installed[i]for i in train))
def run():
    sig=pins();stamp=time.monotonic()
    x=alf();y=web();z=science()
    assert sig==pins()
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,home=x,shop=y,science=z,seconds=time.monotonic()-stamp)))
if __name__=='__main__':
    os.umask(0o077);run()
