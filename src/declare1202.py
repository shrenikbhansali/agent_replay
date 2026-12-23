"""Prepare and seal the native evaluation schedule without reading any evaluation sessions."""
import sqlite3,sys,os
from pathlib import Path
import eval1202 as u
import report1202 as r
from eval1202 import e,w,OUT
from bxproof import ROOT,load,sha,freeze
from trace499 import hx
DESIGN=ROOT/'notes/1202_design.md'
RAW=ROOT/'external/cl-data/skills/webshop/items_human_ins.json'
MODELS=('o37','qwen3')
def arms():
    common=[(str(k),agent,mode)for k in range(1,4)for agent in ('help','solo')for mode in ('cue','none','mix')]
    controls=[('1','base','none')]+[('1','expert',mode)for mode in ('none','cue','mix')]
    labels=[('1',v,'cue')for v in ('swapHelp','swapSolo')]
    assert len(common)==18 and len(controls)+len(labels)==6
    specs=[[env,p,m,*recipe]for env,splits in e.SPLITS.items()for p in splits
           for m in MODELS for recipe in common+controls+labels]
    assert len(set(map(tuple,specs)))==len(specs)==144
    return specs
def cards():
    files=[Path(__file__),Path(u.__file__),Path(r.__file__),ROOT/'src/report1198.py',
           ROOT/'src/report1171.py',ROOT/'src/qwen_panel.py',RAW]
    return dict(**{str(p.relative_to(ROOT)):sha(p)for p in files},**e.transport())
def precheck(env,m):
    """Rebuild only existing training examples and public prompts."""
    assert env in e.SPLITS and m in MODELS and not e.REG.exists()
    w.configure(env,m)
    tk=w.l.c.get_tokenizer(m)
    done={};demo=next(iter(e.SPLITS[env]))
    for environment,panel,model,k,recipe,mode in arms():
        if (environment,panel,model)!=(env,demo,m):continue
        args=[env,'fixture',m,k,recipe,mode]
        data,info=u.data(tk,args)
        assert (not data)==(info is None)==(recipe=='base')
        label=None if info is None else info.get('labels')
        name='/'.join([k,recipe,mode])
        assert name not in done
        done[name]=dict(examples=hx(data),record=hx(info),labels=label,batches=len(data))
        print(env,m,name,len(data),str(label)[:10],flush=True)
    assert len(done)==24
    freeze(OUT/('train_'+env+'_'+m+'.json'),dict(data=done,job=os.environ['SLURM_JOB_ID'],pins=cards()))
def declaration():
    sources=cards()
    assert sources['src/site1202.py']==sha(e.SITE)
    receipt={}
    for env in e.SPLITS:
        common={};labels={}
        for m in MODELS:
            path=OUT/('train_'+env+'_'+m+'.json')
            payload=load(path)
            assert payload['pins']==sources and len(payload['data'])==24
            receipt[env+'/'+m]=dict(job=payload['job'],sha=sha(path))
            for name,obj in payload['data'].items():
                k,recipe,mode=name.split('/')
                label=obj['labels']
                if label is not None:assert labels.setdefault((k,recipe),label)==label,(env,name)
                if recipe in ('help','solo'):
                    assert obj['batches']==common.setdefault(k,obj['batches'])
                    assert obj['batches']==(66 if env=='alf'else 117)
    recipes=sorted(set((x[0],x[2],x[4])for x in arms()))
    records={env+'/'+m+'/'+k:hx(u.pins(env,'fixture',m,k))for env,m,k in recipes}
    return dict(design=str(DESIGN.relative_to(ROOT)),protocol=sha(DESIGN),arms=arms(),measure=sha(Path(u.__file__)),
                analysis=sha(Path(r.__file__)),sources=sources,panels=e.SPLITS,training=receipt,fixture_pins=records)
def main(action,*args):
    if action=='train':return precheck(*args)
    assert action in ('seal','verify','test') and not args
    if action=='test':
        assert not e.REG.exists()
        r.test();print(len(arms()),hx(arms()),len(cards()));return
    if action=='seal':
        assert not e.REG.exists() and not (OUT/'membership.json').exists()
        freeze(e.REG,declaration())
    else:
        assert load(e.REG)==declaration()
        for spec in arms():u.arguments(spec)
        print('verified',len(arms()),sha(e.REG))
if __name__=='__main__':
    os.umask(0o077)
    main(*sys.argv[1:])
