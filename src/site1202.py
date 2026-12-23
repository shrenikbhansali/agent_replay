"""Private WebShop enrollment and simulator. Only the displayed instruction leaves this process."""
import sys,os,json,tempfile,collections,random,contextlib
from pathlib import Path
import site1188 as prior
from site1188 import base
import shop_world as w
from bxproof import ROOT,sha,load,freeze
OUT=ROOT/'results/program/1202'
RAW=w.RAW/'items_human_ins.json'
REG=OUT/'declaration.json'
PUBLIC=OUT/'instructions.json'
PRIVATE=OUT/'sessions.json'
INDEX=OUT/'membership.json'
def locked():
    r=load(REG)
    assert r['panels']['shop']=={'test':500}
    assert r['sources']['src/site1202.py']==sha(Path(__file__))
    assert r['sources'][str(RAW.relative_to(ROOT))]==sha(RAW)
    assert r['protocol']==sha(ROOT/r['design'])
    return sha(REG)
def population():
    # Run only on a CPU after the comparison is frozen. Earlier training sessions
    # are independent check digits for product order and simulated price draws.
    registration=locked()
    assert not os.environ.get('SLURM_JOB_GPUS')
    pr=prior.prices();assert pr['draws']==132650 and pr['products']==1181430
    import orjson
    human=orjson.loads(RAW.read_bytes())
    listed=[];prices={}
    with contextlib.closing(w.connect(prior.FILE))as db:
        for key,ins in human.items():
            row=db.execute('select pos, data from items where id=?',(key,)).fetchone()
            if row is None:continue
            pos,raw=row
            product=orjson.loads(raw)
            assert key==product['asin']
            entry={k:product[k]for k in ('asin','category','query','name','product_category')}
            listed.append((pos,dict(entry,instructions=ins)));prices[key]=product['price']
    assert len(prices)==len(listed)==len(set(p for p,q in listed))
    api=w.reward_api();random.seed(303)
    for _ in range(pr['draws']):random.random()
    assert base.digest(random.getstate())==pr['final']
    goals=api.get_human_goals([v for i,v in sorted(listed)],prices)
    random.seed(233);random.shuffle(goals)
    assert len(goals)==12087
    trusted=load(base.FOLDER/'train_goals.json')
    assert len(trusted)==6571
    assert sha(base.FOLDER/'train_goals.json')==load(base.FOLDER/'index.json')['split']['train']['private']
    assert all(1500<=int(k)<12087 and goals[int(k)]==v for k,v in trusted.items())
    test={str(i).zfill(5):goals[i]for i in range(500)}
    public={k:v['instruction_text']for k,v in test.items()}
    assert all(isinstance(v,str)and v for v in public.values())
    assert set(test).isdisjoint(trusted)
    def audit(f):
        trained=set(map(f,trusted.values()));held=list(map(f,test.values()))
        return dict(unique=len(set(held)),overlap_of_all_training=sum(v in trained for v in held))
    overlap={'product':audit(lambda z:z['asin']),'instruction':audit(lambda z:w.norm(w.stripped(z['instruction_text']))),
             'query':audit(lambda z:w.norm(z['query']))}
    def save(path,content):
        if path.exists():assert load(path)==content
        else:freeze(path,content)
    save(PUBLIC,public);save(PRIVATE,test)
    rec=dict(prices=pr,goals=len(goals),products_with_instructions=len(prices),train_checked=len(trusted),
             n=len(public),overlap=overlap,registered=registration,private=sha(PRIVATE),public=sha(PUBLIC))
    job=os.environ['SLURM_JOB_ID']
    if INDEX.exists():
        orig=load(INDEX)
        assert orig.pop('job')!=job and orig==rec
        freeze(OUT/'verified.json',dict(rec,receipt=sha(INDEX),job=job))
    else:freeze(INDEX,dict(rec,job=job))
    print(rec,flush=True)
class Native(base.Live):
    def __init__(self,loc,test):
        assert not test
        super().__init__(loc,False)
        rec=load(OUT/'verified.json')
        assert rec['registered']==sha(REG)and rec['receipt']==sha(INDEX)
        assert rec['private']==sha(PRIVATE)and rec['public']==sha(PUBLIC)
        actual=load(PRIVATE)
        assert load(PUBLIC)=={k:x['instruction_text']for k,x in actual.items()}
        assert len(actual)==rec['n']==500
        prior.install(self,actual)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='population':population()
    else:
        assert sys.argv[2]=='run'
        phase=os.environ['PAPER_SHOP1202']
        assert phase in ('fixture','test')
        prior.serve(prior.Rehearsal if phase=='fixture'else Native,sys.argv[1])
