"""Generate every proposal and deployment under a predeclared public benchmark plan."""
import contextlib,gzip,os,sqlite3,sys
from pathlib import Path
import native1209 as e
import step1208 as step
from native1209 import ROOT,load,freeze,sha,hx,REG,PLAN,OUT
from step1208 import a,b,l,p,adapter_digest,put,w
from bxproof import tasks,confirm
MODELS=('o37','qwen3')
PROPOSERS=step.VIEWS[1:]
BANK=OUT/'proposals.json'
RECEIPT=OUT/'drafts.json'
VERIFIED=OUT/'drafts_checked.json'
RESERVE=768
MAX=4096-a.CAP
def arms():
    candidates=[['joint',m,'1','draft','0']for m in PROPOSERS]
    recipes=[(str(k),mode,str(dose))for k in (1,2,3)for mode,dose in (
            ('both',0),('both',298),('one',0),('one',298),('none',0))]+[('1','base','0')]
    students=[[c,m,*condition]for c in e.N for m in MODELS for condition in recipes]
    assert len(set(map(tuple,candidates+students)))==len(candidates)+len(students)==67
    return candidates+students
def parse(args):
    assert args in arms()
    corpus,m,k,mode,dose=args
    if mode=='draft':return corpus,m,119301,mode,0
    return (corpus,*step.args_for([m,k,mode,dose]))
def sources():
    paths=[Path(__file__),Path(step.__file__),Path(p.__file__),Path(p.gem.__file__),p.gem.PKG/'SHA256SUMS']
    result={**e.sources(),**{e.localpath(v):sha(v)for v in paths}}
    for m in MODELS:result.update(step.pins(m))
    result.update(p.pins('gemma412'))
    return result
def check_plan():
    card=e.gate()
    assert card['arms']==arms()and all(card['sources'][k]==v for k,v in sources().items())
    return card
def pins(mode):
    info=check_plan()
    files=[REG,e.INDEX,e.PROOF,e.PUBLIC]
    if mode!='draft':files.extend([BANK,RECEIPT,VERIFIED])
    return {**info['sources'],**{e.localpath(x):sha(x)for x in files}}
@contextlib.contextmanager
def setup(m):
    if m=='gemma412':
        with p.setup(m):yield
    else:
        a.setup(m);yield
def bank():
    check=load(VERIFIED)
    assert check['registered']==sha(REG)and check['proposals']==sha(BANK)
    assert check['receipt']==sha(RECEIPT)and check['job']!=load(RECEIPT)['job']
    return load(BANK)
def schema(tk,cat,goal):
    origin=cat[goal['db']]
    def fits(x):
        text=a.prompt({goal['db']:x},goal)
        return len(l.inputs(tk,[text])[0])<=MAX-RESERVE
    if fits(origin):return origin
    # Preserve a literal prefix of the catalog. No use of proposals or outputs in shortening.
    if not fits(''):return None
    lo,hi=0,len(origin)
    while hi-lo>1:
        mid=(lo+hi)//2
        if fits(origin[:mid]):lo=mid
        else:hi=mid
    return origin[:lo]
def batches(data,corpus,tk,offers):
    catalog,goals=data['catalog'],data['goals']
    assert len(goals)==e.N[corpus]
    no=l.inputs(tk,[a.prompt(catalog,g)for g in goals])
    rendered=[catalog[g['db']]if len(x)<=MAX-RESERVE else schema(tk,catalog,g)
              for g,x in zip(goals,no,strict=True)]
    shortened=sum(x!=catalog[g['db']]for x,g in zip(rendered,goals,strict=True))
    digest=hx(rendered)
    for v in (step.VIEWS if offers is not None else ('none',)):
        choices=offers[v][corpus]if v!='none'else [None]*len(goals)
        texts=[a.prompt({g['db']:x or ''},g,draft)for x,g,draft in zip(rendered,goals,choices,strict=True)]
        ids=l.inputs(tk,texts)
        keep=[i for i,row in enumerate(ids)if rendered[i]is not None and len(row)<=MAX]
        assert keep
        yield corpus+'_'+v,[ids[i]for i in keep],keep,dict(render=digest,shortened=shortened,
            missing=len(goals)-len(keep),retained=hx(keep),n=len(goals))
def deploy(node,corpus,tk,r,offers,state):
    data=e.public(corpus);out={};cost={};files=[]
    for name,ids,keep,meta in batches(data,corpus,tk,offers):
        texts,measure=a.generate(node,name,tk,ids,r)
        if r is not None:assert adapter_digest(r)==state
        completions=[None]*meta['n']
        for j,text in zip(keep,texts,strict=True):completions[j]=text
        metric=dict(**measure,panel=meta,all_outputs=hx(completions))
        out[name]=completions;cost[name]=metric;files.append(name+'.jsonl.gz')
    return out,cost,files
def run(args,job,check):
    corpus,m,seed,mode,dose=parse(args)
    node=OUT/job
    if not check and mode!='draft':w.strict.setup('strict')
    with setup(m):
        lock=pins(mode)
        if check:
            saved=load(node/'complete.json')
            assert saved['pins']==lock and saved['job']==job and saved['args']==args
            assert all(sha(node/name)==value for name,value in saved['digests'].items())
            r=None;tk=l.c.get_tokenizer(m);state=saved['state']
        else:
            node.mkdir(parents=True)
            r=l.init(m,seed,node);tk=r.tok
            state=dict(before=adapter_digest(r))
        env=load(node/'environment.json')
        assert 'H200'in env['device']and env['seed']==seed and env['model']==m and env['base']==load(ROOT/'env'/(m+'.json'))
        files=['environment.json'];study=None;budget=None
        if mode not in ('draft','base'):
            budget={'o37':5120,'qwen3':4096}[m]
            xs,study=step.training(tk,e.amended.resources(),seed,mode,dose)
            if check:
                assert saved['training']==study
                bill=load(node/'bill.json')
            else:
                r.budget=budget
                print('fit',args,hx(study),flush=True)
                bill=l.train(r,xs);state['after']=adapter_digest(r)
                put(node/'bill.json',bill)
            l.checkbill(bill,xs)
            assert state['before']!=state['after']and bill['lr']==.0001
            files.append('bill.json')
        else:
            if not check:state['after']=adapter_digest(r)
            assert state['before']==state['after']
        print('weights',state,flush=True)
        metrics={};outputs={}
        offers=None if mode=='draft'else bank()
        for c in (e.N if corpus=='joint'else (corpus,)):
            decoded,summary,paths=deploy(node,c,tk,r,offers,state['after'])
            metrics.update(summary);files+=paths;outputs[c]=decoded
        if mode=='draft':
            advice={c:[text or '[no complete query]'for text in rec[c+'_none']]for c,rec in outputs.items()}
            if check:assert load(node/'answers.json')==advice
            else:freeze(node/'answers.json',advice)
            files.append('answers.json')
        assert lock==pins(mode)
        result=dict(args=args,job=job,pins=lock,training=study,device=env['device'],state=state,budget=budget,
                    metrics=metrics,digests={name:sha(node/name)for name in files})
        if check:
            assert saved==result and job!=os.environ['SLURM_JOB_ID']
            raw={}
            for c,texts in outputs.items():raw.update(e.grade(c,texts))
            assert set(raw)==set(metrics)
            freeze(node/'grades.json',raw)
            index=dict(receipt=sha(node/'complete.json'),verifier=os.environ['SLURM_JOB_ID'])
            freeze(node/'scores.json',dict(index,grades=sha(node/'grades.json')))
            freeze(node/'checked.json',dict(result,**index))
        else:freeze(node/'complete.json',result)
def verified(t):
    info,meta=confirm(OUT,t)
    node=OUT/t['job'];stamp=load(node/'scores.json')
    spec=parse(t['args'])
    assert info['args']==t['args'] and info['pins']==pins(spec[3])
    assert (meta['model'],meta['seed'],meta['gpu'])==(spec[1],spec[2],'h200')
    assert all(stamp[k]==info[k]for k in ('receipt','verifier'))
    assert stamp['grades']==sha(node/'grades.json')
    raw=load(node/'grades.json')
    assert set(info['metrics'])==set(raw)
    for name,row in raw.items():
        c=name.split('_')[0]
        assert [t['id']for t in row]==[i['id']for i in e.public(c)['goals']]
    return info,dict(meta,weights=info['state'],scores=sha(node/'scores.json')),raw
def sealbank(tags):
    check_plan();e.cpu()
    details={};proposals={}
    for t in tasks(tags,'assess1209'):
        c,m,k,mode,d=t['args']
        if mode!='draft':continue
        assert m not in details
        info,details[m],raw=verified(t)
        text=load(OUT/t['job']/'answers.json')
        assert all(len(text[q])==n for q,n in e.N.items())
        proposals[m]=text
    assert set(details)==set(PROPOSERS)
    if BANK.exists():assert load(BANK)==proposals
    else:freeze(BANK,proposals)
    result=dict(registered=sha(REG),tags=tags,proposals=sha(BANK),details=details)
    job=os.environ['SLURM_JOB_ID']
    if RECEIPT.exists():
        first=load(RECEIPT)
        assert first.pop('job')!=job and first==result
        freeze(VERIFIED,dict(result,receipt=sha(RECEIPT),job=job))
    else:freeze(RECEIPT,dict(result,job=job))
def test(model):
    assert not REG.exists()
    # Workflow test on previously scored training-derived material only.
    with setup(model):
        tk=l.c.get_tokenizer(model)
        assert tk.eos_token_id is not None
        dev=a.d.inputs()
        item=next(x for x in dev['goals']if x['pool']=='probe')
        cat={item['db']:dev['catalog'][item['db']]}
        x=schema(tk,cat,item)
        assert x and cat[item['db']].startswith(x)
        huge={item['db']:'name INT, '*5200}
        small=schema(tk,huge,item)
        assert small and len(small)<len(huge[item['db']]) and huge[item['db']].startswith(small)
        if model in MODELS:
            data=e.amended.resources()
            for k in [1,2,3]:
                _,left=step.training(tk,data,119300+k,'both',0)
                _,right=step.training(tk,data,119300+k,'both',298)
                assert all(left[v]==right[v]for v in ('targets','order','prompts','stats'))
        print('tested',model,len(arms()),len(sources()),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    op=sys.argv[1]
    if op=='test':test(sys.argv[2])
    elif op=='run':run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
    elif op=='check':run(sys.argv[3:],sys.argv[2],True)
    elif op=='bank':sealbank(sys.argv[2:])
    else:raise ValueError(op)
