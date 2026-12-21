"""Offline curator. Export a four-type prefix, individually released later demos and read-only questions."""
import sqlite3,sys,os,collections,ast,time,itertools,re
import library594 as lib
from library594 import ROOT,Path,hx,sha,put,load,lang,policy,wording,lessons,panel,own,src,t,audit
OUT=ROOT/'results/program/624'
DOC=ROOT/'notes/624_pre.md'
RULE=ROOT/'external/cl-code/Fanzy27--Evolving-RL/src/data/alfworld/split.py'
LOCK=OUT/'verified.json'
SEED=10624
def files():
    return {str(p.resolve().relative_to(ROOT)):sha(p)for p in (
        RULE,DOC,Path(__file__),Path(lib.__file__),Path(policy.__file__),policy.PUBLIC,Path(lessons.__file__),
        Path(wording.__file__),Path(audit.__file__),wording.LOCK,lessons.LOCK,t.folder('home')/'verified.json',
        src.folder('home','T','I')/'verified.json',src.frame.FILE)}
def identities():
    types={z.targets[0].id:ast.literal_eval(z.value) for z in ast.parse(RULE.read_text()).body
           if isinstance(z,ast.Assign) and getattr(z.targets[0],'id','').startswith('TASK_TYPES_')}
    early=types['TASK_TYPES_1'];late=types['TASK_TYPES_2']
    assert len(early)==4 and len(late)==2 and len(set(early+late))==6
    return {**{k:'E'for k in early},**dict(zip(late,'AB'))}
def packed(r,d):
    assert r['case']==d['id']and r['goal']==d['template']
    q=lessons.human(d)
    steps=[]
    for i,x in enumerate(r['steps']):
        obs=x['obs']
        if i==0:obs=wording.amended(obs,r['goal'],q)
        else:assert lessons.PREFIX not in obs
        assert x['legal']==int(x['cmd']in x['menu'])
        steps.append(dict(obs=obs,menu=x['menu'],cmd=x['cmd'],legal=x['legal']))
    assert steps or not r['approved']
    return dict(case=r['case'],q=q,approved=r['approved'],steps=steps)
def audit_rows(rows,desc,bank):
    w=[r for r in rows if r['approved']]
    pairs=[(r,lib.bind(r,bank))for r in w]
    return dict(n=len(rows),accepted=len(w),lengths=sum(len(r['steps'])for r in rows),
        valid_positions=sum(x['legal']for r in w for x in r['steps']),all_positions=sum(len(r['steps'])for r in w),
        usable=sum(p is not None for r,p in pairs),inconsistent=sum(bool(p)and tuple(lib.label(p))!=audit.triple(desc[r['case']])for r,p in pairs))
def run():
    tic=time.monotonic();signature=files();types=identities()
    groups,desc=audit.enrolled()
    assert len(desc)==816
    cohort={hx(k):types[k.split('/')[2].split('-')[0]]for k in sum(groups.values(),[])}
    assert len(cohort)==816
    history={}
    for kind,label in [('initial','warm'),('demo','acquire')]:
        rows,refs=audit.actions(kind);assert not refs
        assert len(rows)==len(groups[label])and set(r['case']for r in rows)==set(map(hx,groups[label]))
        history.update({r['case']:packed(r,desc[r['case']])for r in rows})
    assert len(history)==696 and not set(history)&set(map(hx,groups['probe']))
    blocks=[groups['warm']]+[src.frame.requests('home','I',i)for i in range(1,7)]
    releases={};criteria={};reports={}
    def add(name,items):
        assert name not in releases
        releases[name]=hx(items)
    def filtered(keys,part):
        return [history[hx(k)]for k in keys if cohort[hx(k)]==part]
    prefix=[filtered(block,'E')for block in blocks]
    assert list(map(len,prefix))==[80]+[64]*6
    bare=lib.learn(prefix[0])
    assert len(bare)==4 and all(s.count('take')==1 and 'use'not in s for s in bare)
    first=sum(prefix,[])
    assert {r['case']for r in first}=={k for k in history if cohort[k]=='E'}
    for name,rows in [('initial',prefix[0]),('release',sum(prefix[1:],[])),('all',first)]:
        reports[name]=audit_rows(rows,desc,bare)
    assert set(lib.learn(first))==set(bare)
    add('early',prefix)
    packages={'early':prefix}
    criteria['support']={k:r['n']for k,r in bare.items()}
    for a in 'AB':
        records=[]
        for i,block in enumerate(blocks):
            items=filtered(block,a)
            assert len(items)==(20 if i==0 else 16)
            records+=sorted(items,key=lambda r:hx([SEED,'release',i,r['case']]))
        assert len(records)==len(set(r['case']for r in records))==116
        assert set(r['case']for r in records)=={k for k in history if cohort[k]==a}
        roles={}
        for i,row in enumerate(records,1):
            name='later/'+a+str(i)
            add(name,row);packages[name]=row
            bank=lib.learn(prefix[0]+records[:i])
            if len(bank)>len(bare)and 'first'not in roles:roles['first']=i
            if i in (1,2,3,4,8,16,32,116):
                roles[str(i)]=audit_rows(records[:i],desc,bank)
        assert len(bank)==5
        roles['new']=sorted(set(bank)-set(bare))
        reports[a]=roles
    prompts=[]
    with lang.live_language('0')('home',groups['probe'])as env:
        for _,block in lang.core.slices(groups['probe'],'home'):
            initial=env.start(block)
            for k,(q,s)in zip(block,initial):
                assert q==lessons.human(desc[hx(k)])and not s['end']and s['score']==0
                prompts.append(dict(case=hx(k),q=q,obs=s['obs'],menu=s['menu'],reset=hx(s)))
            env.finish()
    assert list(map(hx,groups['probe']))==[x['case']for x in prompts]
    assert collections.Counter(cohort[p['case']]for p in prompts)==dict(E=80,A=20,B=20)
    add('questions',prompts);packages['questions']=prompts
    early_q=set(lessons.norm(x['q'])for x in first)
    whole_q=set(lessons.norm(x['q'])for x in history.values())
    criteria['matches']={}
    for a in 'EAB':
        q=[lessons.norm(x['q'])for x in prompts if cohort[x['case']]==a]
        criteria['matches'][a]=dict(n=len(q),early=sum(w in early_q for w in q),whole=sum(w in whole_q for w in q))
    assert signature==files()
    for label,item in packages.items():assert put(OUT/(label+'.json'),item)==releases[label]
    proof=put(OUT/'cohorts.json',dict(roles=cohort,types=types,rows=reports,criteria=criteria))
    print('verified',put(LOCK,dict(job=os.environ['SLURM_JOB_ID'],pins=signature,files=releases,proof=proof,seconds=time.monotonic()-tic)))
    print('coverage',reports['all'],criteria['matches'],reports['A']['first'],reports['B']['first'])
if __name__=='__main__':
    os.umask(0o077);run()
