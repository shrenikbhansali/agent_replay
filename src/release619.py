"""Eligibility audit using only the training indices, code and number of items."""
import ast,random,sys,os,collections
from trace499 import ROOT,Path,sha,put,hx,json
EXT=ROOT/'external/cl-code'
OUT=ROOT/'results/program/619'
E=EXT/'Yifan-Song793--ETO'
V=E/'eval_agent'
R=EXT/'princeton-nlp--WebShop'
S=EXT/'JasonZhujp--Skill0_5'
P=R/'web_agent_site'
Q=E/'envs/webshop/src/webshop/web_agent_site'
U=S/'agent_system/environments/env_package/webshop/webshop/web_agent_site'
TRAIN=V/'data/webshop/train_indices.json'
SC=V/'data/sciworld/train_indices.json'
SK=EXT/'zjunlp--SkillNet/experiments/src/scienceworld/data/train_indices.json'
N=ROOT/'.bench/shop/corpus_full/index.json'
PROOF=ROOT/'results/program/614/verified.json'
def proof(t,*phrases):
    content=t.read_text()
    for x in phrases:assert x in content,(t,x)
def code(f,name):
    a,=[n for n in ast.parse(f.read_text()).body if isinstance(n,ast.FunctionDef)and n.name==name]
    if f==Q/'engine/goal.py'and name=='get_human_goals':
        logs={'print(len(all_products))',"print('Number of Goals:', len(goals))"}
        assert {ast.unparse(x)for x in a.body}&logs==logs
        a.body=[x for x in a.body if ast.unparse(x)not in logs]
    return ast.dump(a)
def run():
    scripts=[V/'main.py',V/'tasks/webshop.py',V/'envs/webshop_env.py',R/'baseline_models/env.py',S/'scripts/train_webshop_ood.sh',
         S/'data_preprocess/preprocess_webshop_ood.py',ROOT/'src/shop_index.py']
    files=[Path(__file__),ROOT/'notes/619_pre.md',N,PROOF,TRAIN,SC,SK,*scripts]
    for p in (P,Q,U):
        files.extend([p/'engine/goal.py',p/'engine/engine.py',p/'envs/web_agent_text_env.py'])
    sig={str(q.resolve().relative_to(ROOT)):sha(q)for q in files}
    assert sha(SC)==sha(SK)==json.loads(PROOF.read_bytes())['pins']['local'][str(SK.relative_to(ROOT))]
    proof(scripts[0],'WebAgentTextEnv(observation_mode="text", human_goals=True)')
    proof(scripts[1],'session_id = idx','eval_agent/data/webshop/train_indices.json')
    proof(scripts[2],'self.session_id = self.task.session_id','self.env.reset(self.session_id)')
    proof(scripts[3],'range(1500, len(self.env.server.goals))')
    proof(scripts[4],'env.seed=0','env.webshop.use_small=False','env.webshop.human_goals=True')
    proof(scripts[5],'random.seed(args.seed)','random.shuffle(goals)','range(1500, len(goals))','default=0')
    proof(scripts[6],'random.seed(233);random.shuffle(goals)')
    for p in (P,Q):
        proof(p/'envs/web_agent_text_env.py','random.seed(233)','random.shuffle(self.goals)','idx = session_int','goal = self.goals[idx]')
    proof(U/'envs/web_agent_text_env.py','random.seed(seed)','random.shuffle(self.goals)')
    for name in ('get_goals','get_human_goals'):
        assert len({code(p/'engine/goal.py',name)for p in (P,Q,U)})==1
    assert code(P/'engine/engine.py','load_products')==code(Q/'engine/engine.py','load_products')
    n=json.loads(N.read_bytes())['goals']
    assert n==12087
    ids=json.loads(TRAIN.read_bytes())
    assert all(type(k)==int and 0<=k<n for k in ids)
    def bands(items):
        return dict(collections.Counter('train'if k>=1500 else 'dev'if k>=500 else 'test'for k in items))
    def permutation(s):
        x=list(range(n));random.Random(s).shuffle(x);return x
    orig,alt=permutation(233),permutation(0)
    inv={v:i for i,v in enumerate(orig)}
    matrix={k:bands(inv[w]for w in items)for k,items in [('first',alt[:500]),('second',alt[500:1500]),('last',alt[1500:])]}
    assert len(inv)==len(set(alt))==n
    assert sum(sum(m.values())for m in matrix.values())==n
    eto=dict(rows=len(ids),unique=len(set(ids)),by_row=bands(ids),by_id=bands(set(ids)))
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],sources=sig,science=sha(SC),n=n,eto=eto,shuffle=matrix,
         permutation_digest=hx([orig,alt]),version=sys.version)))
    print(eto,matrix)
if __name__=='__main__':
    os.umask(0o077);run()
