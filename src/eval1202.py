"""Train once and evaluate both deployments with the published simulators.

For fixtures use known training sessions. Anything else requires an explicit
registration limiting the requested comparisons before any keys are read.
"""
import sqlite3,os,sys
from pathlib import Path
import readout1202 as e
import same1198 as w
import action1199 as edit
from bxproof import ROOT,load,sha,freeze
from trace499 import hx
from successor1168 import adapter_digest
from readout1202 import OUT
RECIPES=('base','expert','priorA','priorI','solo','help','swapSolo','swapHelp','allSolo','allHelp','hideHelp','randomHelp','matchedHelp')
MODES=('none','cue','mix')
def arguments(args):
    env,panel,m,k,recipe,mode=args
    assert m in ('o37','qwen3','phi14') and k in ('1','2','3')
    assert env in e.SIZE and recipe in RECIPES and mode in MODES
    if recipe=='base':assert k=='1' and mode=='none'
    if recipe.startswith('swap'):assert mode!='mix'
    if recipe in ('hideHelp','randomHelp','matchedHelp'):assert mode=='cue'
    record=e.gate(env,panel)
    if record:
        assert record['measure']==sha(Path(__file__)) and args in record['arms']
    base={'alf':116800,'shop':119100}[env]
    if recipe in ('base','expert'):base={'alf':115400,'shop':117100}[env]
    return env,panel,m,base+int(k),recipe,mode
def pins(env,panel,m,recipe):
    files=[Path(__file__),ROOT/'src/qwen_panel.py']
    if env=='alf':
        core=w.a.c.pins(m) if recipe=='expert' else w.a.pins(m)
    else:
        core=w.b.pins(m,w.SHOPS['o37'])
    if recipe not in ('base','expert','priorA','priorI'):
        core.update(edit.pins(env,m,'o37'))
    files.extend([Path(w.__file__),Path(w.r97.__file__),Path(w.l.__file__),Path(w.a.u.__file__)])
    return {**e.pins(env,panel),**core,**{str(k.relative_to(ROOT)):sha(k)for k in files}}
def data(tk,args):
    env,_,m,seed,recipe,mode=arguments(args)
    if recipe=='base':
        return [],None
    if recipe=='expert':
        if env=='alf':
            rule={'cue':'always','none':'never','mix':'mix'}[mode]
            return w.a.c.dataset(tk,seed,'memory','memory',rule)
        return w.b.b.dataset(tk,{'cue':'advised','none':'independent','mix':'half'}[mode],seed)
    if recipe.startswith('prior'):
        arm=recipe[-1]
        if env=='alf':
            return w.a.dataset(tk,seed,'o37','cue',arm,'common',mode)
        return w.b.dataset(tk,w.SHOPS['o37'],'o37',arm,'cue','common',mode,seed)
    view='none' if recipe.lower().endswith('solo') else 'cue'
    group='all' if recipe.startswith('all') else 'common'
    spec=[env,m,str(seed),'o37','A',view,group,mode]
    if recipe in ('solo','help','allSolo','allHelp'):
        return w.fit_data(tk,spec)
    op=recipe.removesuffix('Solo').removesuffix('Help')
    return edit.fit_data(tk,spec+[op])
def preflight(env,m):
    w.configure(env,m)
    tk=w.l.c.get_tokenizer(m)
    for recipe in RECIPES:
        mode='none' if recipe=='base' else 'cue'
        args=[env,'fixture',m,'1',recipe,mode]
        lock=pins(env,'fixture',m,recipe)
        xs,ds=data(tk,args)
        assert lock==pins(env,'fixture',m,recipe)
        print(env,m,recipe,len(xs),hx(ds),flush=True)
def run(args,job,check):
    env,panel,m,seed,recipe,mode=arguments(args)
    if not check:w.r97.setup('strict')
    w.configure(env,m)
    node=OUT/job
    lock=pins(env,panel,m,recipe)
    budget=({'phi14':2304}.get(m,5120) if env=='alf' else {'qwen3':4096,'phi14':2688}.get(m,5120))
    r,tk,state=w.init(node,m,seed,budget,check)
    meta=load(node/'environment.json')
    assert meta['seed']==seed and meta['model']==m and meta['base']==load(ROOT/'env'/(m+'.json'))
    xs,ds=data(tk,args)
    if check:
        prev=load(node/'complete.json')
        assert prev['training']==ds and prev['args']==args and prev['pins']==lock
    print('fit',args,hx(ds),len(xs),flush=True)
    files=['environment.json']
    if xs:
        w.learn(r,node,xs,state)
        files.append('bill.json')
    else:
        assert recipe=='base'
        if not check:state['after']=adapter_digest(r)
        assert state['after']==state['before']
    print('trained',state['after'],flush=True)
    metrics,traces,audit=e.score(env,panel,node,tk,r,state['after'])
    files+=traces
    assert pins(env,panel,m,recipe)==lock
    info=dict(job=job,args=args,pins=lock,training=ds,state=state,metrics=metrics,budget=budget,
              device=meta['device'],members=hx(e.members(env,panel)),digests={f:sha(node/f)for f in files})
    print(args,metrics,flush=True)
    if check:
        verifier=os.environ['SLURM_JOB_ID']
        assert prev==info and job!=verifier
        receipt=sha(node/'complete.json')
        freeze(node/'validation.json',dict(receipt=receipt,verifier=verifier,audit=audit))
        freeze(node/'checked.json',dict(info,receipt=receipt,verifier=verifier))
    else:freeze(node/'complete.json',info)
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='preflight':preflight(*sys.argv[2:])
    elif sys.argv[1]=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif sys.argv[1]=='check':run(sys.argv[3:],sys.argv[2],True)
    else:raise ValueError(sys.argv[1])
