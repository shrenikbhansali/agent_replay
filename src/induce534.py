"""A rule is one public guard and one deterministic command selector. Learn ordered rules from successes."""
import sqlite3,math,collections,re,functools,time,os,sys
from record531 import ROOT,Path,sha,hx,load,put,json,folder,read
from shop525 import option_sets,products,stripped,norm,click,BUTTONS
from shop_action import parts,overlap
from grid507 import control
OUT=ROOT/'results/program/534'
PLAN=ROOT/'notes/534_pre.md'
DOMAINS=('grid','shop','home')
def pins(d):
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),PLAN,ROOT/'src/record531.py',folder(d)/'verified.json',
           ROOT/'src/shop525.py',ROOT/'src/shop_action.py',ROOT/'src/shop_world.py',ROOT/'src/grid507.py']}
@functools.lru_cache(maxsize=100000)
def words(s):
    return tuple(re.findall(r'[a-z]+|\d+',s.lower()))
STOP=set('an the you a your on some at to in of is it for with from then'.split())
def terms(s):return {v for v in words(s)if not v.isdigit()and v not in STOP}
def verb(s):return (words(s)or ('blank',))[0]
def unique(out,k,candidates):
    if len(candidates)==1:out[k]=candidates[0]
def best(out,k,options,scores,first=False):
    if not options:return
    winners=[c for c,x in zip(options,scores)if x==max(scores)]
    unique(out,k,winners)
    if first:out[k+'/first']=winners[0]
def shop_values(goal,obs,menu,past):
    guards={'site'};sel={};actions=[]
    tags=menu['clickables']
    if menu['has_search_bar']:
        guards.add('search')
        for k,z in [('request',norm(goal)),('sansprice',norm(stripped(goal))),('content',' '.join(parts(stripped(goal))))]:
            if z:sel['search/'+k]='search['+z+']'
        actions=list(dict.fromkeys(sel.values()))
    elif 'buy now'in tags:
        guards.add('details');sel['submit']=click('buy now')
        groups,info=option_sets(obs,menu)
        chosen=set()
        for h in reversed(past):
            if 'buy now'not in h['menu']['clickables']:break
            if h['cmd'].startswith('click['):chosen.add(h['cmd'][6:-1])
        open_groups=[g for g in groups if not chosen.intersection(g['values'])]
        guards.add('pending'if open_groups else 'complete')
        actions=[click(k)for k in tags if k not in BUTTONS]+[sel['submit']]
        if open_groups:
            g=open_groups[0];opts=g['values'];guards.add('field='+norm(g['name'])[:32])
            sel['next/first']=click(opts[0])
            scores=[overlap(stripped(goal),v,True)for v in opts]
            for j,name in ((17,'phrase'),(1,'precision'),(0,'recall'),(10,'bigram')):
                best(sel,'next/'+name,[click(c)for c in opts],[x[j]for x in scores],True)
    else:
        guards.add('list')
        rows=products(obs,menu);actions=[click(x['key'])for x in rows]
        if rows:
            sel['top']=actions[0]
            scores=[overlap(stripped(goal),x['title'])for x in rows]
            for i,name in ((0,'recall'),(1,'precision'),(2,'cosine'),(9,'bigram'),(12,'numbers')):
                best(sel,'title/'+name,actions,[s[i]for s in scores],True)
    return guards,sel,actions
def menus(d,goal,obs,menu,past):
    if d=='grid':
        visited={(x['obs'],x['cmd'])for x in past}
        ids=control(menu,obs,visited,'F')
        return [menu[i]for i in ids]
    assert d=='home'
    return list(menu)
def agents(d,goal,obs,menu,past):
    acts=menus(d,goal,obs,menu,past)
    guards=set();sel={};q=terms(goal);t=words(goal)
    old={x['cmd']for x in past}
    last=past[-1]['cmd']if past else ''
    lastv=verb(last)if last else 'first'
    # All phase estimates are based only on prior, visibly effective commands.
    prev=[x['obs']for x in past[1:]]+[obs]if past else []
    changed=[verb(x['cmd'])for x,y in zip(past,prev)if not y.startswith('Nothing happens.')and
             x['obs']!=y and verb(x['cmd'])not in ('go','open','examine','look','inventory','turn')]
    phase=changed[-1]if changed else 'start'
    guards.update(('last='+lastv,'prior='+phase,'firstword='+t[0],'long'if len(past)>=3 else 'early'))
    if obs.startswith('Nothing happens.'):guards.add('nothing')
    if 'closed'in obs:guards.add('closed')
    if 'locked'in obs:guards.add('locked')
    for w in sorted(q):
        guards.add('request='+w)
        guards.add('after='+phase+'/request='+w)
    groups=collections.defaultdict(list)
    for a in acts:groups[verb(a)].append(a)
    intro=past[0]['obs']if past else obs
    details={a:terms(a)for a in acts}
    before=terms(last)
    for v,cs in groups.items():
        guards.add('has/'+v)
        unique(sel,v+'/unique',cs)
        sel[v+'/first']=cs[0]
        fresh=[c for c in cs if c not in old]
        if fresh:sel[v+'/new']=fresh[0]
        matches=[len(details[a]&q)for a in cs]
        if max(matches):
            guards.add('mentions/'+v)
            best(sel,v+'/request',cs,matches,True)
            tail=[a for a in cs if t[-1]in details[a]]
            unique(sel,v+'/lastword',tail)
            if tail:
                sel[v+'/lastword/first']=tail[0]
                places=[intro.lower().find(a.split(' to ')[-1])for a in tail]
                if all(u>=0 for u in places):sel[v+'/lastword/entry']=tail[places.index(min(places))]
        previous=[len(before&details[a])for a in cs]
        if max(previous):best(sel,v+'/recent',cs,previous,True)
        if v in ('turn','move','drop','look','inventory'): 
            for a in cs:
                if len(words(a))<=2:sel['literal/'+a]=a
        if v=='go':
            for a in cs:
                w=words(a)
                if len(w)!=4 or not w[-1].isdigit()or w[1]!='to':continue
                label=w[2]
                sel.setdefault('go/'+label,a)
                if a in fresh:sel.setdefault('try/'+label,a)
    return guards,sel,acts
def describe(d,q,obs,menu,past):
    if d=='shop':g,s,a=shop_values(q,obs,menu,past)
    else:g,s,a=agents(d,q,obs,menu,past)
    g.add('*')
    if not past:g.add('initial')
    assert set(s.values())<=set(a)
    return g,s,a
def propose(program,description):
    guards,sel,acts=description
    for j,rule in enumerate(program):
        if rule['guard']in guards and rule['selector']in sel:
            return dict(index=j,action=sel[rule['selector']])
    return None
def fold(goal):return int(hx(['534/fold',norm(goal)])[:12],16)%5
def samples(d,rows):
    out=[]
    for i,g in enumerate(rows):
        history=[]
        for j,r in enumerate(g['steps']):
            obs=r['obs'];menu=r['menu']
            guards,sel,options=describe(d,g['goal'],obs,menu,history)
            out.append((i,j,guards,sel,options,r['cmd'],r['role']))
            history.append(dict(obs=obs,menu=menu,cmd=r['cmd']))
    return out
STRIDE=64
def episodes(mask,base):
    for k in (1,2,4,8,16,32):mask|=mask>>k
    return mask&base
def complexity(pair):
    a,b=pair
    return (0 if a=='*'else 1,len(a)+len(b),a,b)
def programs(cases,n):
    # Each disjoint 64-bit word holds one whole earlier episode. Each bit is a time within it.
    g=collections.defaultdict(int);s=collections.defaultdict(int);h=collections.defaultdict(int)
    allmask=0;start=sum(1<<(STRIDE*i)for i in range(n))
    for i,j,guards,sel,actions,cmd,role in cases:
        assert 0<=j<STRIDE
        b=1<<(STRIDE*i+j);allmask|=b
        for label in guards:g[label]|=b
        for key,val in sel.items():
            s[key]|=b
            if val==cmd:h[key]|=b
    # Collapse indistinguishable training proposals without consulting the held-out fold.
    table={}
    for u,p in g.items():
        if p.bit_count()<6:continue
        for v,ok in h.items():
            good=p&ok
            if good.bit_count()<6:continue
            fires=p&s[v];key=(fires,good)
            if key not in table or complexity((u,v))<complexity(table[key]):table[key]=(u,v)
    rules=[];remain=allmask
    for _ in range(48):
        pick=None;criteria=None
        for (allfire,good),(u,v)in table.items():
            hit=remain&allfire
            if hit.bit_count()<6:continue
            support=episodes(hit,start).bit_count()
            if support<6:continue
            mistakes=episodes(hit&~good,start).bit_count()
            if 10*mistakes>support:continue
            correct=support-mistakes
            quality=(-(correct-5*mistakes),mistakes,-(hit&good).bit_count(),*complexity((u,v)))
            if criteria is None or quality<criteria:
                criteria=quality;pick=(hit,dict(guard=u,selector=v,support=support,mistakes=mistakes))
        if pick is None:break
        rules.append(pick[1]);remain^=pick[0]
    return rules
def measure(pred):
    out={}
    for role in ['all',*sorted(set(x['role']for x in pred))]:
        rows=[x for x in pred if role=='all'or x['role']==role]
        out[role]=dict(n=len(rows),goals=len(set(v['i']for v in rows)),fires=sum(v['fired']for v in rows),
            exact=sum(v['right']for v in rows),outside=sum(v['outside']for v in rows),possible=sum(v['possible']for v in rows))
    return out
def compile_bank(d):
    tic=time.monotonic();rows=[r for r in read(d)if r['approved']];cats=[fold(x['goal'])for x in rows]
    items=samples(d,rows);predictions=[];policies=[]
    for k in range(6):
        fit=[z for z in items if cats[z[0]]!=k]
        p=programs(fit,len(rows));policies.append(p)
        test=[z for z in items if cats[z[0]]==k or k==5]
        assert test
        result=[]
        for i,j,guards,sel,options,cmd,role in test:
            step=propose(p,(guards,sel,options))
            result.append(dict(i=i,j=j,role=role,fired=int(step is not None),right=int(step is not None and step['action']==cmd),
              outside=int(cmd not in options),possible=int(cmd in sel.values()),prediction=step))
        print(d,k,len(fit),len(p),measure(result)['all'],round(time.monotonic()-tic,2),flush=True)
        if k<5:predictions.extend(result)
    predictions.sort(key=lambda r:(r['i'],r['j']))
    assert [(r['i'],r['j'])for r in predictions]==[(v[0],v[1])for v in items]
    return dict(domain=d,pins=pins(d),data=hx(rows),program=policies[-1],oof=policies[:-1],fold=cats,
        results=predictions,stats=measure(predictions),fit=measure(result))
def run(d):
    start=time.monotonic();z=compile_bank(d)
    print(z['stats'])
    print('done',put(OUT/(d+'.json'),dict(**z,job=os.environ['SLURM_JOB_ID'],seconds=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

