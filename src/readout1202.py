"""Published ALFWorld and WebShop clients, with separate training fixtures for testing."""
import sqlite3,os,sys,json,zipfile,tempfile,subprocess,contextlib,gzip
from pathlib import Path
from bxproof import ROOT,load,sha,freeze
from trace499 import hx
import bridge1187 as alf
import rehearse1188 as shop
import shopnext1191 as sb
from successor1168 import adapter_digest
from bridge1187 import s
OUT=ROOT/'results/program/1202'
PLAN=ROOT/'notes/1202_pre.md'
SITE=ROOT/'src/site1202.py'
REG=OUT/'declaration.json'
SPLITS={'alf':{'unseen':134,'seen':140},'shop':{'test':500}}
SIZE={'alf':14,'shop':48}
def transport():
    files=[Path(__file__),Path(shop.__file__),SITE,PLAN,ROOT/'src/bridge521.py',ROOT/'src/local524.py',
           ROOT/'src/echo1183.py',ROOT/'src/shopnext1191.py',ROOT/'src/bxproof.py',ROOT/'src/intervals1168.py']
    return {**alf.pins(),**shop.pins(),**{str(p.relative_to(ROOT)):sha(p)for p in files}}
def gate(env,panel):
    if panel=='fixture':
        assert env in SIZE
        return
    assert panel in SPLITS[env]
    record=load(REG)
    assert record['panels'][env][panel]==SPLITS[env][panel]
    assert record['protocol']==sha(ROOT/record['design'])
    assert all(record['sources'][k]==x for k,x in transport().items())
    return record
def pins(env,panel):
    record=gate(env,panel)
    supersets=transport()
    if record:
        supersets.update({str(f.relative_to(ROOT)):sha(f)for f in (REG,ROOT/record['design'])})
        if env=='shop':
            for f in ('membership.json','verified.json','instructions.json'):
                supersets[str((OUT/f).relative_to(ROOT))]=sha(OUT/f)
    return supersets
def alfkeys(panel):
    if panel=='fixture':return s.h.panels()['probe'][:SIZE['alf']]
    gate('alf',panel)
    split='valid_'+panel
    with zipfile.ZipFile(alf.orig.GAME)as z:
        keys=[k for k in z.namelist()if k.startswith('json_2.1.1/'+split+'/')and k.endswith('/game.tw-pddl')]
    assert len(set(keys))==len(keys)==SPLITS['alf'][panel]
    assert all(alf.parts(k)for k in keys)
    with zipfile.ZipFile(alf.orig.TASK)as z:
        paths=set(z.namelist())
        assert all(k.replace('game.tw-pddl','traj_data.json')in paths for k in keys)
    return sorted(keys,key=lambda k:hx([1202,split,k]))
def shopkeys(panel):
    if panel=='fixture':
        return {str(i).zfill(5):q for i,q in enumerate(list(sb.sh.split('probe').values())[:SIZE['shop']])}
    gate('shop',panel)
    proof=load(OUT/'verified.json')
    assert proof['registered']==sha(REG)and proof['receipt']==sha(OUT/'membership.json')
    src=OUT/'instructions.json'
    assert proof['public']==sha(src)
    public=load(src);assert list(public)==[str(i).zfill(5)for i in range(SPLITS['shop'][panel])]
    return public
def members(env,panel):
    assert env in SIZE
    return alfkeys(panel)if env=='alf'else shopkeys(panel)
def populate():
    gate('shop','test')
    assert not os.environ.get('SLURM_JOB_GPUS')
    sig,name=(ROOT/'env/shop-7798824.sha256').read_text().split()
    assert ROOT/name==shop.base.PACK and sha(shop.base.PACK)==sig
    with tempfile.TemporaryDirectory()as folder:
        subprocess.run(['tar','xf',str(shop.base.PACK),'-C',folder],check=True)
        env=dict(os.environ,PYTHONPATH=':'.join(map(str,[folder,ROOT/'src',ROOT/'external/cl-code/princeton-nlp--WebShop'])),
                 PYTHONHASHSEED='0',PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        for k in ('LD_PRELOAD','PYTHONHOME'):env.pop(k,None)
        subprocess.run([str(shop.base.PY),'-S',str(SITE),'population'],env=env,check=True)
@contextlib.contextmanager
def client(panel):
    gate('shop',panel)
    assert 'PAPER_SHOP1202'not in os.environ
    os.environ['PAPER_SHOP1202']=panel
    try:
        with shop.shop(SITE)as env:yield env
    finally:del os.environ['PAPER_SHOP1202']
def fixed(panel):
    goals=shopkeys(panel);lock=pins('shop',panel)
    cards={}
    with client(panel)as env:
        for choice in ('LL','XL'):
            results=[]
            for i in range(0,len(goals),48):
                subset=dict(list(goals.items())[i:i+48])
                results.extend(sb.w.run_batch(env,subset,choice))
            rows=[[z['exact'],z['reward'],len(z['actions']),int(z['reason']=='submitted')]for z in results]
            assert len(rows)==len(goals)
            cards[choice]=dict(outcomes=rows,checksum=hx(results),starts=hx([g['first']for g in results]))
            print(choice,panel,len(rows),sum(z[0]for z in rows),sum(z[1]for z in rows)/len(rows),flush=True)
    assert cards['LL']['starts']==cards['XL']['starts']
    assert env.summary['actions']==sum(row[2]for v in cards.values()for row in v['outcomes'])
    assert env.summary.get('settled',0)==sum(row[3]for v in cards.values()for row in v['outcomes'])
    assert lock==pins('shop',panel)
    content=dict(sources=lock,panel=panel,n=len(goals),sessions=hx(list(goals.items())),summary=env.summary,controls=cards)
    dest=OUT/('controls_'+panel+'.json')
    job=os.environ['SLURM_JOB_ID']
    if dest.exists():
        prev=load(dest)
        assert prev.pop('job')!=job and prev==content
        freeze(OUT/('verified_'+panel+'.json'),dict(job=job,receipt=sha(dest),**content))
    else:freeze(dest,dict(job=job,**content))
def households(node,keys,view,tk,r,engine):
    dest=node/(view+'.jsonl.gz')
    expected=sb.b.readrows(dest)if r is None else None
    rows=[]
    original=s.h.parts
    s.h.parts=alf.parts
    try:
        with gzip.open(dest,'rt'if r is None else'xt',compresslevel=3)as f:
            for i in range(0,len(keys),32):
                batch=keys[i:i+32]
                prev=None if expected is None else expected[i:i+32]
                out=s.batch(engine,batch,tk,view,r,prev)
                if r is not None:
                    for row in out:print(json.dumps(row,separators=(',',':')),file=f)
                    f.flush()
                else:assert out==prev
                rows.extend(out)
                print(view,len(rows),s.metrics(rows)['wins'],flush=True)
    finally:s.h.parts=original
    assert list(map(hx,keys))==[z['key']for z in rows]
    if r is None:assert rows==expected
    return s.metrics(rows),rows
def score(env,panel,node,tk,r,state,views=('none','cue')):
    keys=members(env,panel);metrics={};audit={};traces=[]
    def after(view):
        if r is not None:assert adapter_digest(r)==state
        traces.append(view+'.jsonl.gz')
    if env=='alf':
        rows={}
        with alf.pool(keys)as engine:
            for v in views:
                metrics[v],rows[v]=households(node,keys,v,tk,r,engine)
                after(v)
        if r is None:
            for v in views:
                check=alf.verify_gym(keys,rows[v]);audit[v]=check
                assert check['wins']==metrics[v]['wins']['50']and check['actions']==metrics[v]['actions']
                assert check['errors']==metrics[v]['illegal']and check['tasks']==len(keys)
                print('gym',v,check['wins'],len(keys),flush=True)
    else:
        with client(panel)as env:
            for v in views:
                metrics[v]=sb.b.evaluate(node,env,keys,v,r,tk)
                after(v)
        assert env.summary['n']==len(views)*len(keys)
        assert env.summary.get('settled',0)==sum(v['checkout']for v in metrics.values())
        assert env.summary['actions']==sum(v['actions']for v in metrics.values())
        if r is None:audit['rewards']=env.summary
    return metrics,traces,audit
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='populate':populate()
    elif sys.argv[1]=='fixed':fixed(sys.argv[2])
    else:raise ValueError(sys.argv[1])
