"""Use only already scored training trajectories to test a separate offline WebShop worker."""
import os,sys,sqlite3,tempfile,subprocess,json,contextlib
from pathlib import Path
from bxproof import ROOT,sha,load,freeze
import buyer1171 as b
import bridge521 as base
import local524 as local
OUT=ROOT/'results/program/1188'
PLAN=ROOT/'notes/1188_pre.md'
SITE=ROOT/'src/site1188.py'
PARENT='7924876'
def pins():
    files=[SITE,Path(__file__),PLAN,ROOT/'src/stage524.py',ROOT/'src/site508.py',ROOT/'src/site521.py',
           ROOT/'src/products508.py',ROOT/'src/shop_world.py',b.OUT/PARENT/'checked.json',
           ROOT/'results/program/508/products.json',ROOT/'env/shop-7798824.sha256']
    return {**b.pins('o37'),**{str(f.relative_to(ROOT)):sha(f)for f in files}}
def prices():
    sig,name=(ROOT/'env/shop-7798824.sha256').read_text().split()
    assert ROOT/name==base.PACK and sha(base.PACK)==sig
    with tempfile.TemporaryDirectory()as folder:
        subprocess.run(['tar','xf',str(base.PACK),'-C',folder],check=True)
        env=dict(os.environ,PYTHONPATH=':'.join(map(str,[folder,ROOT/'src',ROOT/'external/cl-code/princeton-nlp--WebShop'])),
                  PYTHONHASHSEED='0',PYTHONNOUSERSITE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
        for k in ('LD_PRELOAD','PYTHONHOME'):env.pop(k,None)
        dest=Path(folder)/'price.json'
        subprocess.run([str(base.PY),'-S',str(SITE),'prices',str(dest)],env=env,check=True)
        return load(dest)
@contextlib.contextmanager
def shop(site):
    local.available()
    expected=sha(site);before=base.CODE;base.CODE=site
    try:
        with tempfile.TemporaryDirectory()as loc:
            env=base.TextShop(loc,'run')
            try:yield env
            except BaseException:env.cleanup();raise
            else:env.close()
        assert expected==sha(site)
    finally:base.CODE=before
def rehearse():
    data=load(b.OUT/PARENT/'checked.json')
    assert data['args']==['o37','independent','117101','probe','384']
    assert data['pins']==b.pins('o37')
    dest=b.OUT/PARENT/'none.jsonl.gz';assert sha(dest)==data['digests'][dest.name]
    rows=b.readrows(dest)[:48]
    goals=list(b.sh.split('probe').items())[:48]
    assert len(rows)==48 and [r['key']for r in rows]==[b.hx(k)for k,_ in goals]
    aliases=[str(i).zfill(5)for i in range(len(goals))]
    with shop(SITE)as env:
        views=env.start(aliases)
        for i,z in enumerate(rows):assert b.hx(views[i])==z['steps'][0]['before']
        for t in range(b.CAP):
            commands={i:r['steps'][t]['cmd']for i,r in enumerate(rows)if t<len(r['steps'])}
            if not commands:break
            answers=env.step(commands)
            for i,v in answers.items():
                assert b.hx(views[i])==rows[i]['steps'][t]['before']
                assert b.hx(v)==rows[i]['steps'][t]['after']
                views[i]=v
        for v,r in zip(views,rows,strict=True):
            assert v[2:]==[r['reward'],r['settled']]
    stats=b.metrics(rows)
    assert env.summary==dict(n=48,settled=stats['checkout'],actions=stats['actions'])
    return stats
if __name__=='__main__':
    os.umask(0o077)
    job=os.environ['SLURM_JOB_ID']
    rec=dict(job=job,sources=pins(),prices=prices(),replayed=rehearse())
    print(rec['replayed'])
    freeze(OUT/job/'checked.json',rec)
