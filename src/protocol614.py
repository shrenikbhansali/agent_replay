"""Public training eligibility and cohort overlap across three household and shopping protocols."""
import sqlite3,sys,os,re,ast,tarfile,collections
import protocol606 as prior
from protocol606 import ROOT,Path,hx,sha,load,put,seq,literals,b,tempfile,EXT
from build523 import DIR,LIST
OUT=ROOT/'results/program/614'
DOC=ROOT/'notes/614_pre.md'
SK=EXT/'JasonZhujp--Skill0_5'
AF=SK/'agent_system/environments/env_package/alfworld/alfworld/agents/environment/alfred_tw_env.py'
WS=SK/'agent_system/environments/env_package/webshop/envs.py'
RULE=SK/'scripts/train_alfworld_ood.sh'
SPLIT=SK/'data_preprocess/preprocess_webshop_ood.py'
SW=EXT/'zjunlp--SkillNet/experiments/src/scienceworld/data/train_indices.json'
EVI=EXT/'Zhouyaner--eviskill/scripts/build_scienceworld_split.py'
ARCHIVE=DIR/'simulator-src.tar'
RECEIPT=prior.OUT/'verified.json'
def pins():
    return dict(prior=prior.pins(),local={str(p.relative_to(ROOT)):sha(p)for p in (
        Path(__file__),DOC,AF,WS,RULE,SK/'scripts/train_webshop_ood.sh',SPLIT,SW,EVI,ARCHIVE,
        prior.TASKS,RECEIPT,LIST,Path(prior.__file__))})
def alf(old):
    table=literals(AF,'TASK_TYPES')
    split=[]
    for k in ('id','ood'):
        ids=ast.literal_eval(re.search(r"\+env\.alfworld_ood\."+k+r"_task_types='(\[[0-9,]+\])'",RULE.read_text()).group(1))
        split.append([table[i]for i in ids])
    assert sorted(sum(split,[]))==sorted(table.values())
    assert old==prior.alf()
    counts={}
    for key,x in old.items():
        a,c=[sum(x['by_family'].get(s,0)for s in names)for names in split]
        assert a+c==x['n']
        counts[key]=dict(early=a,late=c,evolving_early=x['four'],evolving_late=x['two'])
    return dict(rules=split,counts=counts)
def web(old):
    target=next(s for s in ast.parse(WS.read_text()).body if isinstance(s,ast.FunctionDef)and s.name=='classify_webshop_goal')
    assert ast.unparse(target.body[1])=='goal = instruction_text.lower()'
    rows=[];clause=target.body[2]
    while isinstance(clause,ast.If):
        items=clause.test.args[0].generators[0].iter
        assert ast.unparse(clause.test).startswith('any((kw in goal for kw in [')
        rows.append((ast.literal_eval(clause.body[0].value),tuple(ast.literal_eval(items))))
        clause,=clause.orelse
    assert ast.literal_eval(clause.value)=='other'
    assert tuple(rows)==literals(prior.SHOP,'groups')and old==prior.web()
    assert 'train_range = set(range(1500, len(goals)))'in SPLIT.read_text()
    q=load(seq.web.PUBLIC)
    def mapped(x):
        return next((key for key,word in rows if any(w in x.lower()for w in word)),'other')
    assert dict(collections.Counter(map(mapped,q.values())))==old['all']['categories']
    return dict(groups=len(rows),words=sum(len(v)for k,v in rows),coverage=old['all'],identical=True)
def science(old):
    assert sha(ARCHIVE)=={ROOT/s:h for h,s in (k.split()for k in LIST.read_text().splitlines())}[ARCHIVE]
    with tarfile.open(ARCHIVE)as f:
        script=f.extractfile('simulator/src/main/scala/scienceworld/runtime/pythonapi/PythonInterface.scala').read().decode()
    for code in ('Range(0, maxVariations).toList','math.floor(indices.length / 4).toInt',
       'indices.grouped(groupSize).toList','val train = groups(0) ++ groups(1)','val dev = groups(2)',
       'var test = groups(3)','if (groups.length > 4) test = groups(3) ++ groups(4)'):
        assert code in script
    declared={x['task_id']:x['task_name']for x in load(prior.TASKS)}
    with tempfile.TemporaryDirectory()as d:
        Env=b.setup(d);w=Env(envStepLimit=30)
        try:
            from scienceworld.utils import infer_task
            assert not w.goldPathGenerated and dict(w.tasks)==declared
            sizes={v:int(w.get_max_variations(v))for k,v in declared.items()}
            assert min(sizes.values())>4 and len(sizes)==30
            assert all(sizes[declared[k]]==n for k,n in old['actual'].items())
            pairs=[(infer_task(s),i)for s,i in load(SW)]
        finally:w.close()
    indices=literals(EVI,'MAIN_TRAIN_INDICES')
    assert len(set(pairs))==len(pairs)==1483 and len(set(indices))==len(indices)==96
    chosen=[pairs[i]for i in indices]
    assert collections.Counter(collections.Counter(s for s,i in chosen).values())=={4:24}
    guard=seq.protect.pilot()['withheld']
    train=load(b.base.OUT/'science.json')['variations']
    expected={}
    for s,n in sizes.items():
        q=n//4
        expected[s]=dict(total=n,train=2*q,development=q,test=n-3*q,cap=min(n-3*q,10))
        if s in train:assert set(train[s]['train'])==set(range(2*q))
    def study(rows):
        by=collections.defaultdict(collections.Counter)
        for s,i in rows:
            if s not in sizes:k='unrecognized'
            elif i<0 or i>=sizes[s]:k='outside'
            elif i<expected[s]['train']:
                k='protected'if i in guard.get(s,[])else 'eligible'
            elif i<3*(sizes[s]//4):k='development'
            else:k='test'
            by[s][k]+=1
        return dict(n=len(rows),families=len(by),counts=dict(sum(by.values(),collections.Counter())),by_type={k:dict(v)for k,v in by.items()},
                    cap=sum(expected[s]['cap']for s in by if s in expected))
    return dict(version='1.3.0 e8216d6',task_sizes=expected,totals=dict(sum(map(collections.Counter,expected.values()),collections.Counter())),
          rule=hx(script),skillnet=study(pairs),candidate=study(chosen),unseen_names=sorted(set(sizes)-set(k for k,i in pairs)))
def run():
    sig=pins();previous=load(RECEIPT)
    assert previous['pins']==sig['prior']
    x=alf(previous['home']);y=web(previous['shop']);z=science(previous['science'])
    assert pins()==sig
    print(x['counts']['all'],y['words'],z['totals'],z['skillnet']['counts'],z['candidate']['counts'])
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],pins=sig,alf=x,web=y,science=z)))
if __name__=='__main__':
    os.umask(0o077);run()
