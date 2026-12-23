"""Pair alternative suggestions on fixed, public observations without querying task rewards."""
import sys,os,sqlite3,json,gzip,collections,contextlib
from pathlib import Path
import same1198 as w
from same1198 import a,b,l,g
from trace499 import hx
from bxproof import ROOT,load,sha,freeze
OUT=ROOT/'results/program/1206'
PLAN=ROOT/'notes/1206_pre.md'
PANEL=OUT/'panels.json'
PROOF=OUT/'verified.json'
VIEWS=('none','cue','left','right')
ENVS=('alf','shop')
def sources():
    refs=[PLAN,Path(__file__),ROOT/'src/trace499.py',ROOT/'src/bxproof.py',
          ROOT/'src/fixed1191.py',b.OUT/'simple_verified.json',a.st.LOCK,a.s.LOCK]
    refs+=[Path(m.__file__)for m in (w,a,b,a.u,a.s,a.s.a,a.h,b.b,b.w,b.e)]
    return {**a.s.a.pins(),**b.w.proofs(),**{str(f.relative_to(ROOT)):sha(f)for f in refs}}
def select(env,key,options,suggestion):
    if not suggestion:return None,'no_offer'
    if suggestion not in options:return None,'unavailable'
    candidates=sorted(set(options)-{suggestion},key=lambda opt:hx([1206,env,key,opt]))
    if len(candidates)<2:return None,'too_few'
    return [suggestion,*candidates[:2]],'eligible'
def alf():
    goals=a.u.panels()[0];samples=[]
    assert len(goals)==212
    with a.h.pool(3,goals)as client:
        for i in range(0,len(goals),40):
            batch=goals[i:i+40]
            obs=client.reset(batch)
            for j,k in enumerate(batch):
                intro,menu,ended=obs[j]
                assert not ended
                line=a.s.cue(intro,[])
                info=a.h.extract(intro)
                item=info['target']
                prefix='If still looking for '+str(item)+', try '
                if line=='No suggestion.':offer=None
                else:
                    assert item and line.startswith(prefix)and line.endswith('.')
                    offer=line[len(prefix):-1]
                options=[place for place in info['places']if 'go to '+place in menu]
                alt,status=select('alf',hx(k),options,offer)
                samples.append(dict(key=hx(k),status=status,alternatives=alt,
                    context=dict(intro=intro,menu=menu,prefix=prefix),start=hx(obs[j])))
    assert [v['key']for v in samples]==list(map(hx,goals))
    return samples
def shop():
    goals=b.target();samples=[]
    assert len(goals)==384
    with b.w.shop()as client:
        for i in range(0,len(goals),48):
            part=list(goals.items())[i:i+48]
            init=client.start([k for k,v in part])
            actions={j:'search['+(b.w.norm(b.w.stripped(q))or b.w.norm(q))+']'for j,(_,q)in enumerate(part)}
            assert all(v!='search[]'for v in actions.values())
            states=client.step(actions)
            for j,(k,goal)in enumerate(part):
                state=states[j]
                assert not state[-1]and not init[j][-1]
                x=b.b.observation(goal,[actions[j]],[init[j],state])
                choices=[v['key']for v in b.b.listings(state)]
                menu=state[1]
                assert all(y in menu['clickables']for y in choices)
                alt,status=select('shop',hx(k),choices,x['suggestion'])
                samples.append(dict(key=hx(k),status=status,alternatives=alt,context=dict(obs=x,menu=menu),
                                    start=hx(init[j]),after=hx(state)))
    assert client.summary['n']==len(samples)==client.summary['actions']==len(goals)
    assert [v['key']for v in samples]==list(map(hx,goals))
    fixed=load(b.OUT/'simple_verified.json')
    assert hx([x['start']for x in samples])==fixed['controls']['LL']['starts']
    return samples
def records(env):
    card=load(PANEL)
    assert card['sources']==sources()
    file=OUT/(env+'.jsonl.gz')
    assert sha(file)==card['data'][env]['file']
    allrows=b.b.readrows(file)
    assert hx(allrows)==card['data'][env]['signature']
    return allrows
def prepare(env,rows,view):
    assert view in VIEWS
    msgs=[];values=[]
    for row in rows:
        assert row['status']=='eligible'
        x=row['context'];choices=row['alternatives']
        assert len(set(choices))==3
        real=choices[0]
        alt=None if view=='none'else choices[VIEWS.index(view)-1]
        if env=='alf':
            msg=a.s.render(x['intro'],[],x['menu'],'none'if alt is None else'cue')
            if alt is not None:
                before='Memory suggestion: '+x['prefix']+real+'.\n'
                assert msg[1]['content'].count(before)==1
                msg[1]['content']=msg[1]['content'].replace(before,'Memory suggestion: '+x['prefix']+alt+'.\n')
            actions=['go to '+z for z in choices]
            assert all(q in x['menu']for q in actions)
        else:
            assert env=='shop'and x['obs']['suggestion']==real
            msg=b.b.present(dict(x['obs'],suggestion=alt),alt is not None)
            actions=[b.w.click(z)for z in choices]
            assert all(q in x['menu']['clickables']for q in choices)
        msgs.append(msg);values.append(actions)
    return msgs,values
def audit(env,items):
    selected=[row for row in items if row['status']=='eligible']
    assert selected
    original,actions=prepare(env,selected,'cue')
    for view in ('left','right'):
        alt,other=prepare(env,selected,view)
        assert other==actions
        for row,m,v in zip(selected,original,alt,strict=True):
            real=row['alternatives'][0];choice=row['alternatives'][VIEWS.index(view)-1]
            prefix=row['context']['prefix']if env=='alf'else'The listing helper recommends '
            old=prefix+real+'.';new=prefix+choice+'.'
            assert m[0]==v[0]and m[1]['content'].count(old)==1
            assert m[1]['content'].replace(old,new)==v[1]['content']and m!=v
    return dict(status=dict(collections.Counter(z['status']for z in items)),n=len(items),
                keys=hx([z['key']for z in items]),eligible=hx([z['key']for z in selected]),
                options=hx(actions),signature=hx(items))
def collect():
    lock=sources();meta={};OUT.mkdir(parents=True,exist_ok=True)
    for env,fn in [('alf',alf),('shop',shop)]:
        samples=fn()
        proof=audit(env,samples)
        file=OUT/(env+'.jsonl.gz')
        if file.exists():assert b.b.readrows(file)==samples
        else:
            with gzip.open(file,'xt',compresslevel=3)as f:
                for row in samples:print(json.dumps(row,separators=(',',':')),file=f)
        print(env,proof['status'],flush=True)
        meta[env]=dict(proof,file=sha(file))
    assert lock==sources()
    record=dict(sources=lock,data=meta);job=os.environ['SLURM_JOB_ID']
    if PANEL.exists():
        old=load(PANEL)
        assert old.pop('job')!=job and old==record
        freeze(PROOF,dict(job=job,receipt=sha(PANEL),**record))
    else:freeze(PANEL,dict(job=job,**record))
def payload(env):
    assert env in ENVS
    primary=load(PANEL);proof=load(PROOF)
    assert proof.pop('job')!=primary.pop('job')and proof.pop('receipt')==sha(PANEL)
    assert proof==primary
    allrows=records(env)
    return [z for z in allrows if z['status']=='eligible']
if __name__=='__main__':
    os.umask(0o077);assert sys.argv[1]=='collect'
    collect()
