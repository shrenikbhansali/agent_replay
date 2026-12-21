"""Private scorer bridge. Pass only a ticket's user-facing text and a tool callback to a learner."""
import json,sys,hashlib,importlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SIM=ROOT/'.bench/retail'
ORIGINAL=ROOT/'external/cl-code/Infini-AI-Lab--ServeLearnBench'
DEST=ROOT/'results/cl/retail'
TAGS=('l1','l2','l3')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fp(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def put(path,v):
    path.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if path.exists():assert path.read_text()==text,path
    else:path.write_text(text)
    return sha(path)
def source():
    d=SIM.with_suffix('.json')
    assert sha(d)=='963c822252a20f9350aa5f554abae55bcb0abbeb1179222c92351d13ddeb5ddd'
    index=json.loads(d.read_text())
    assert set(index['files'])=={str(p.relative_to(SIM))for p in SIM.rglob('*')if p.is_file()}
    for k,v in index['files'].items():assert sha(SIM/k)==v['hash']
    sys.path.insert(0,str(SIM))
    import pydantic
    assert pydantic.__version__=='2.12.5'and sys.version_info[:2]==(3,12)
    return index['commit']
COMMIT=source()
from servelearnbench import protocol
from servelearnbench.engine.env import Env
from servelearnbench.engine.types import Action
def make(tier):
    assert tier in TAGS
    b=importlib.import_module(f'servelearnbench.domains.retail.{tier}.timeline').get_bundle()
    protocol.stamp_serving(b['serving'])
    return b
def engine(b):
    return Env(load_data=b['load_data'],tools=b['tools'],policy=b['policy_md'],workflow=b['workflow_md'],
                 docs_toc=b['docs_toc'],verifier=b.get('verifier'))
def validate(tier,serving):
    f=ORIGINAL/f'dataset/data/retail_{tier}/serving.jsonl'
    with f.open()as stream:
        expected=[json.loads(line)['instruction']for line in stream]
    assert [x.instruction for x in serving]==expected
    return fp(expected)
def responses(env):
    actions=[]
    def ask(name,**kwargs):
        assert not actions or actions[-1][0]!='finish'
        assert len(actions)<protocol.ENGINE_TOOL_BUDGET or name=='finish'
        ans=env.step(Action(name=name,kwargs=kwargs))
        actions.append((name,kwargs,ans.observation))
        return ans.observation
    return ask,actions
