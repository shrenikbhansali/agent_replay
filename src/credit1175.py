"""What if both curricula contained the same actual hints and expert commands?"""
import sqlite3,collections,sys,os,random,contextlib,json
from pathlib import Path
import pairs1173 as p
import marginals1174 as d
import successor1168 as u
import cxlearn938 as l
from successor1168 import s,st,h,sha,put,hx,load,read,ROOT
OUT=ROOT/'results/program/1175'
PLAN=ROOT/'notes/1175_pre.md'
PAIRS=p.OUT/'7925400'/'checked.json'
SITE=d.OUT/'7925489'
MATCH=SITE/'checked.json'
FIXED=('slotverb','exact','plain')
def pins(m):
    paths=[Path(__file__),PLAN,Path(p.__file__),Path(d.__file__),Path(u.__file__),PAIRS,MATCH,
           st.LOCK,Path(st.__file__),*[SITE/(k+'.json')for k in FIXED]]
    return dict(s.pins(m,'memory'),**{str(f.relative_to(ROOT)):sha(f)for f in paths})
def assignment(rr,rule,seed):
    if rule in ('never','always'):return {v['key']:rule=='always' for v in rr}
    if rule.endswith(('_high','_low')):
        level,side=rule.split('_')
        info=load(MATCH);assert info['selected']=='slotverb'and level in FIXED
        assert info['pins']==p.pins()and info['plan']==sha(d.PLAN)and info['source']==sha(Path(d.__file__))
        path=SITE/(level+'.json')
        assert info['results'][level]['hash']==sha(path)
        plans=load(path);d.organize(rr)
        assert info['results'][level]['stats']==d.check(rr,plans,level)
        return {k:vals[int(side=='low')]for k,vals in plans.items()}
    assert rule in ('early','late','mix','hide','show','search','navigate')
    chosen={}
    for i in range(0,len(rr),8):
        group=rr[i:i+8]
        def score(v):
            yes=v['matches']['memory']and v['search']
            base={'early':v['slot'],'late':-v['slot'],'mix':0,'hide':int(yes),'show':-int(yes),
                  'search':int(v['search']),'navigate':int(v['cmd'].startswith('go to '))}[rule]
            return base,hx([1160,seed,v['key']])
        for pos,v in enumerate(sorted(group,key=score)):chosen[v['key']]=pos<4
    assert sum(chosen.values())==888
    return chosen
def dataset(tk,seed,teacher,helper,rule):
    assert teacher in s.a.MODES and helper in (*s.a.MODES,'exchange')
    if rule not in ('always','never'):assert teacher==helper=='memory'
    rr=list(p.examples(teacher));mask=assignment(rr,rule,seed)
    assert len(mask)==len(rr)==1776
    changes={}
    if helper=='exchange':
        assert rule=='always'and teacher=='memory'
        plan=load(PAIRS);assert plan['pins']==p.pins()
        changes=p.resolve(rr,plan['pairs']['strict'])
        assert len(changes)==124
    targets=[];messages=[None]*len(rr);selected=[];shown=[];verbs=[];by_game=collections.Counter()
    matched=useful=search=0;context=[]
    for show in (False,True):
        idx=[i for i,v in enumerate(rr)if mask[v['key']]==show]
        if not idx:continue
        text,_=s.prompts(tk,[rr[i]['inputs']for i in idx],'cue'if show else 'none')
        for i,msg in zip(idx,text,strict=True):
            v=rr[i]
            if show:
                dest=changes.get(v['key'],v['dest']['memory'if helper=='exchange'else helper])
                line=p.render(v['item'],dest)
                old='Memory suggestion: '+v['line']+'\n';new='Memory suggestion: '+line+'\n'
                assert msg[1]['content'].count(old)==1
                msg[1]['content']=msg[1]['content'].replace(old,new,1)
                shown.append(line);selected.append(v['cmd']);verbs.append([v['slot'],v['cmd'].split(' ')[0]])
                by_game[v['game']]+=1
                hit=int(dest is not None and v['cmd']=='go to '+dest)
                matched+=hit
                useful+=hit*v['search'];search+=int(v['search'])
            messages[i]=msg
    for v in rr:
        targets.append((v['key'],v['cmd'],v['index']))
        context.append(hx(v['inputs']))
    if rule not in ('always','never'):assert len(by_game)==222 and set(by_game.values())=={4}
    if helper=='exchange':assert sorted(shown)==sorted(v['line']for v in rr)
    order=list(range(len(rr)));random.Random(seed).shuffle(order)
    chunks=[[(targets[i][0],messages[i],targets[i][1],1.)for i in order[j:j+8]]for j in range(0,len(order),8)]
    xs=l.tokenize(tk,chunks)
    return xs,dict(labels=hx([targets[i]for i in order]),stats=l.summarize(xs),contexts=hx(context),masks=hx(mask),
                 shown=len(shown),text=hx(sorted(shown)),commands=hx(sorted(selected)),slotverb=hx(sorted(verbs)),
                 matched=matched,search=search,matched_search=useful,inputs=hx(xs))
def configure(m):
    if m=='qwen3':
        import qwen_panel
        qwen_panel.configure('fit')
    l.MODELS=tuple(set(l.MODELS+(m,)))
def preflight(m):
    configure(m);tk=l.c.get_tokenizer(m)
    for condition in ('slotverb','exact','content'):
        data=[]
        for k in ('low','high'):
            rule='always'if condition=='content'else condition+'_'+k
            helper='exchange'if condition=='content'and k=='low'else 'memory'
            xs,rec=dataset(tk,115401,'memory',helper,rule)
            print(m,condition,k,rec['matched'],rec['stats'],flush=True)
            if condition=='content'and k=='high':
                ref,old=s.dataset(tk,115401,'visible')
                assert old['labels']==rec['labels']and old['inputs']==rec['inputs']and xs==ref
            data.append(rec)
        a,b=data
        for key in ('stats','contexts','shown','text','labels'):assert a[key]==b[key],(key,a[key],b[key])
        assert a['inputs']!=b['inputs']and b['matched']>a['matched']
        if condition=='slotverb':assert a['slotverb']==b['slotverb']and b['matched']-a['matched']==115
        if condition=='exact':assert a['commands']==b['commands']and b['matched']-a['matched']==70
        if condition=='content':assert a['masks']==b['masks']and b['matched']-a['matched']==124
    print('All token and exposure checks passed')
@contextlib.contextmanager
def alternative(mode):
    original=s.cue
    if mode!='memory':s.cue=lambda intro,hist:p.cue(mode,intro,hist)
    try:yield
    finally:s.cue=original
def run(args,job,check):
    model,seed,teacher,helper,rule,block=args;seed=int(seed)
    assert model in s.MODELS and block in ('probe','stream','both')
    configure(model)
    cl=pins(model);path=OUT/job
    if check:
        prev=load(path/'complete.json')
        assert prev['args']==args and prev['job']==job and prev['pins']==cl
        assert all(sha(path/f)==dig for f,dig in prev['digests'].items())
        state=prev['state'];r=None;tk=l.c.get_tokenizer(model)
    else:
        path.mkdir(parents=True);r=l.init(model,seed,path);tk=r.tok
        if model in ('phi14','ms24'):r.budget=2304
        state=dict(before=u.adapter_digest(r))
    env=load(path/'environment.json')
    assert env['model']==model and env['seed']==seed and env['base']==load(ROOT/'env'/(model+'.json'))
    xs,ds=dataset(tk,seed,teacher,helper,rule)
    if check:
        assert ds==prev['training']
        bill=load(path/'bill.json')
    else:
        print(args,'fit',ds,flush=True)
        bill=l.train(r,xs);put(path/'bill.json',bill)
        state['after']=u.adapter_digest(r)
    l.checkbill(bill,xs);assert bill['lr']==1e-4 and state['before']!=state['after']
    files=['bill.json','environment.json']
    metrics={}
    views=['none','cue']
    if helper in ('hash','human'):views.append(helper)
    for name in ('probe','stream')if block=='both'else (block,):
        if name=='probe':keys=h.panels()['probe']
        else:
            keys,allocation=st.design();assert allocation==load(st.LOCK)
        assert len(keys)==120
        for view in views:
            key=name+'_'+view
            with alternative('memory'if view in ('none','cue')else view):
                metrics[key]=u.deploy(path,key,keys,'none'if view=='none'else 'cue',r,tk)
            files.append(key+'.jsonl')
            if not check:assert u.adapter_digest(r)==state['after']
    assert pins(model)==cl
    rec=dict(args=args,job=job,pins=cl,state=state,training=ds,metrics=metrics,device=env['device'],
             digests={f:sha(path/f)for f in files})
    if check:
        assert rec==prev and job!=os.environ['SLURM_JOB_ID']
        put(path/'checked.json',dict(rec,verifier=os.environ['SLURM_JOB_ID'],receipt=sha(path/'complete.json')))
    else:put(path/'complete.json',rec)
if __name__=='__main__':
    op=sys.argv[1]
    if op=='preflight':preflight(sys.argv[2])
    else:
        assert op in ('run','check')
        run(sys.argv[3:]if op=='check'else sys.argv[2:],sys.argv[2]if op=='check'else os.environ['SLURM_JOB_ID'],op=='check')
