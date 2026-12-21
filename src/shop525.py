"""Single and multiple inspection controls on the native WebShop text client."""
from local524 import ROOT,Path,os,sys,json,hx
from local524 import available,base,private,load,sha,put,files as sourcefiles,PROOF as localproof
import tempfile,contextlib
@contextlib.contextmanager
def shop():
    # Validate both versions with their respective original paths, then dispatch only the verified local worker.
    available()
    with tempfile.TemporaryDirectory()as loc:
        before=base.CODE
        base.CODE=Path(private.__file__)
        try:w=base.TextShop(loc,'run')
        finally:base.CODE=before
        try:yield w
        except BaseException:w.cleanup();raise
        else:w.close()
from shop_world import norm,stripped,words
from shop_action import parts,overlap,limit
import re,time,statistics,collections
OUT=ROOT/'results/program/525'
PLAN=ROOT/'notes/525_pre.md'
CAP=15
SCRIPTS=('AL','LL','XL')
ACTORS=('ML','LM','MM','AM')
def sources():
    return [Path(__file__),PLAN,base.SPLIT,base.PROOF,localproof,*sourcefiles(),*[ROOT/f'src/{s}.py'for s in
            ('shop_world','shop_action','shop_backend','shop_queries','trace499')]]
def proofs():
    return {str(p.relative_to(ROOT)):sha(p)for p in sources()}
def goals(group='bank'):
    pop=available();assert group in ('bank','probe','development')
    public=load(base.PUBLIC)
    return {k:public[k]for k in pop[group]}
def tokens(x):return [v.strip()for v in x.split(' [SEP] ')if v.strip()]
def click(x):return 'click['+x+']'
NAV={'back to search','next >','< prev','search'}
BUTTONS=NAV|{'buy now','description','features','attributes','reviews'}
def products(obs,menu):
    fields=tokens(obs);index={v.lower():j for j,v in enumerate(fields)}
    results=[]
    for tag in menu['clickables']:
        if tag in NAV:continue
        k=index.get(tag.lower())
        title=fields[k+1] if k is not None and k+1<len(fields)else ''
        price=fields[k+2]if k is not None and k+2<len(fields)else ''
        results.append(dict(key=tag,title=title,price=price,rank=len(results)))
    assert len(results)<=10
    return results
def option_sets(obs,menu):
    # Group only using adjacent visible controls. No inspection of product metadata or HTML.
    labels=[v for v in menu['clickables']if v not in BUTTONS]
    cursors=set(labels);groups=[];heading='option';prev=False;seen=set()
    fields=tokens(obs)
    start=next((j for j,v in enumerate(fields)if v.lower()=='< prev'),-1)
    ambiguities=unreachable=0
    for val in fields[start+1:]:
        if val.lower().startswith(('price:','rating:'))or val.lower()in ('description','buy now'):break
        if val in cursors:
            if val in seen:ambiguities+=1;continue
            if val!=val.lower()or ']'in val or '['in val or '\n'in val or not val.strip()or len(val)>1500:
                unreachable+=1;continue
            if not prev:groups.append(dict(name=heading,values=[]))
            groups[-1]['values'].append(val);prev=True;seen.add(val)
        else:prev=False;heading=val
    return groups,dict(visible=len(labels),unbound=len(cursors-seen),ambiguous=ambiguities,unreachable=unreachable)
def lex(goal,task,item):
    q=stripped(goal)
    if task=='open':
        b=item['title'];f=overlap(q,b);v=overlap(q,b,True)
        prices=[float(x)for x in re.findall(r'\$([\d]+(?:\.[\d]+)?)',item['price'].replace(',',''))]
        too=mid=0
        if prices:
            mx=limit(goal)
            too=int(min(prices)>mx);mid=int(.5*(min(prices)+max(prices))>mx)
        return f[0]+.15*f[1]+.2*f[9]+.32/(1.+item['rank'])-.95*too-.15*mid+.1*f[12]+.12*v[0]
    assert task=='option'
    f=overlap(q,item,True);v=overlap(q,item)
    return 4.*f[17]+1.5*f[1]+f[3]+f[10]+.2*v[1]
def event(goal,task,candidates,context=None):
    return dict(goal=goal,task=task,candidates=candidates,context=context,lex=[lex(goal,task,c)for c in candidates])
def deterministic(ev,method):
    assert method in ('L','A')
    idx=0 if method=='A'else max(range(len(ev['lex'])),key=lambda k:ev['lex'][k])
    return dict(which=idx,method=method)
def found(evt,infos):
    # Each inspected page adds public option evidence for the reranking step.
    val=[]
    for k,groups in infos:
        score=evt['lex'][k]
        for group in groups:
            fit=max(lex(evt['goal'],'option',x)for x in group['values'])
            score+=.10*min(3.,fit)-.15
        val.append((score,k))
    return max(val,key=lambda z:z[0])[1]
class Trial:
    def __init__(self,goal,view,mode):
        assert mode in (*ACTORS,*SCRIPTS)
        assert view[1]['has_search_bar']and not view[-1] and goal.strip()in view[0]
        self.goal=goal;self.mode=mode;self.view=view
        self.first=hx(view);self.steps=[];self.events=[];self.audit=collections.Counter();self.stop=None
        self.generator=self.go()
        self.advance(None)
    def advance(self,a):
        self.next=self.generator.send(a)
        if self.next['kind']=='end':self.stop=self.next['why']
    def act(self,cmd):
        assert cmd and len(cmd)<2048
        return (yield dict(kind='command',text=cmd))
    def decide(self,ev,policy):
        record=yield dict(kind='select',method=policy,content=ev)
        j=record['which'];assert 0<=j<len(ev['lex'])
        self.events.append(dict(step=len(self.steps),task=ev['task'],state=hx(ev),n=len(ev['lex']),**record))
        return j
    def go(self):
        q=norm(stripped(self.goal))or norm(self.goal)
        if not q:yield dict(kind='end',why='blank')
        view=yield from self.act('search['+q+']')
        candidates=products(*view[:2]);self.audit['listings']+=len(candidates)
        self.audit['empty_titles']+=sum(not c['title']for c in candidates)
        if not candidates:yield dict(kind='end',why='no results')
        ev=event(self.goal,'open',candidates)
        if self.mode[0]=='X':
            pool=sorted(range(len(candidates)),key=lambda i:-ev['lex'][i])[:3]
            preview=[]
            for i in pool:
                view=yield from self.act(click(candidates[i]['key']))
                self.audit['previews']+=1
                if 'buy now'not in view[1]['clickables']:yield dict(kind='end',why='preview failed')
                groups,meta=option_sets(*view[:2]);preview.append((i,groups))
                view=yield from self.act(click('< prev'))
                if products(*view[:2])!=candidates:yield dict(kind='end',why='page changed')
            idx=found(ev,preview)
            self.events.append(dict(step=len(self.steps),task='open',state=hx(ev),n=len(candidates),which=idx,method='X'))
        else:idx=yield from self.decide(ev,self.mode[0])
        item=candidates[idx]
        view=yield from self.act(click(item['key']))
        if 'buy now'not in view[1]['clickables']:yield dict(kind='end',why='item failed')
        groups,meta=option_sets(*view[:2]);self.audit.update(meta);self.audit['groups']+=len(groups)
        picked=[]
        for g in groups:
            if len(self.steps)+1>=CAP:self.audit['skipped_at_cap']+=1;continue
            opt=g['values']
            context=dict(item=item,group=g['name'],picked=list(picked))
            j=yield from self.decide(event(self.goal,'option',opt,context),self.mode[1])
            view=yield from self.act(click(opt[j]));picked.append(opt[j])
        yield from self.act(click('buy now'))
        yield dict(kind='end',why='checkout failed')
    def step(self,y):
        assert not self.stop and self.next['kind']=='command'
        cmd=self.next['text'];self.steps.append([cmd,hx(y),y[2],y[3]])
        if hx(self.view[:2])==hx(y[:2]):self.audit['same_text']+=1
        self.view=y
        if y[-1]:
            assert cmd=='click[buy now]'
            self.stop='submitted'
        elif len(self.steps)==CAP:self.stop='limit'
        else:self.advance(y)
    def finish(self):
        assert self.stop
        return dict(first=self.first,actions=self.steps,events=self.events,reason=self.stop,reward=self.view[2],
                    exact=int(self.view[2]==1),stats=dict(self.audit))
def run_batch(w,goals,mode,policy=None):
    env=w.start(list(goals))
    games={i:Trial(q,x,mode)for i,(q,x)in enumerate(zip(goals.values(),env))}
    for j in range(CAP):
        need={}
        for i,g in games.items():
            if g.stop or g.next['kind']!='select':continue
            tag=g.next['method'];ev=g.next['content']
            if tag=='M':need[i]=ev
            else:g.advance(deterministic(ev,tag))
        if need:
            decisions=policy(need,games)
            assert set(need)==set(decisions)
            for i,dec in decisions.items():games[i].advance(dec)
        actions={i:g.next['text']for i,g in games.items()if not g.stop}
        if not actions:break
        fresh=w.step(actions)
        for i,y in fresh.items():games[i].step(y)
    return [g.finish()for g in games.values()]
def play(folder,modes,target,reader=None):
    start=time.monotonic();modes=list(modes);keys=list(target)
    n=0;filename=folder/'paths.jsonl';steps=0;terminal=0
    with shop()as w,filename.open('x')as f:
        for j in range(0,len(keys),48):
            block={i:target[i]for i in keys[j:j+48]}
            for v in modes:
                batch=run_batch(w,block,v,reader);assert len(batch)==len(block)
                for u,result in zip(block,batch):
                    print(json.dumps([u,v,result],allow_nan=False,separators=(',',':')),file=f)
                    n+=1;steps+=len(result['actions']);terminal+=int(result['reason']=='submitted')
                f.flush()
            print('played',j,len(block),n,steps,round(time.monotonic()-start,1),flush=True)
    assert w.summary==dict(n=n,actions=steps,settled=terminal)
    return dict(path=sha(filename),job=os.environ['SLURM_JOB_ID'],order=hx(keys),modes=modes,server=w.summary,
                 seconds=time.monotonic()-start,pins=proofs())
def fixed():
    target=goals();assert len(target)==384
    d=OUT/'fixed';d.mkdir(parents=True,exist_ok=False)
    doc=play(d,SCRIPTS,target)
    print(put(d/'complete.json',doc))
if __name__=='__main__':
    os.umask(0o077);fixed()
