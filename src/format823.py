"""Rearrange the same target fields. Produce exact counterbalanced pairs and one shared controller action."""
import sqlite3,collections,functools,os,time,sys,itertools,math
import paired802 as paired
from paired802 import original,ref,prev,fit,ROOT,Path,hx,sha,put,load,t,panel,lib,choose,gen,CAP,cur,credit,loss
from house783 import cold,data
OUT=ROOT/'results/program/823'
DOC=ROOT/'notes/823_pre.md'
FORMS='FL'
ARMS='BAMPQ'
TREAT={'B':'00','A':'++','M':'--','P':'+-','Q':'-+'}
PERM={'F':(0,1,2),'L':(1,2,0)}
def config(m,s,v):
    assert len(v)==1 and v in ARMS
    a=ref.config(m,s)
    a.copy=v;a.batch=16
    # The learner uses this flag only to choose the uniform or weighted implementation.
    a.policy='B'if v=='B'else'A'
    return a
def loc(m,s):return OUT/m/(s+'.json')
def pins(a):
    p=paired.pins(paired.config(a.m,a.order,'B'))
    for f in (paired.path(a.m,a.order),DOC,Path(__file__),Path(paired.__file__),Path(choose.grammar.__file__)):
        p['files'][str(f.resolve().relative_to(ROOT))]=sha(f)
    return p
def render(values,form):
    assert len(values)==3 and all(s and '\n'not in s and s.strip()==s for s in values)
    return '\n'.join(values[i]for i in PERM[form])
def interpret(text,bank,v):
    vals=text.split('\n');assert len(vals)==3
    call=' | '.join(vals[PERM[v].index(i)]for i in range(3))
    p=lib.decode(call,bank)
    assert p and call==lib.emit(p)and render(call.split(' | '),v)==text
    return call
def message(x,bank,demos,v):
    old=cold.message(x,bank,[])
    ui='\nUse this exact syntax on one line, without commentary: routine | object | destination'
    stub,end=old.split(ui)
    msg=stub+'\nGive exactly three lines, no commentary, with these fields in order:\n'+render(['routine','object','destination'],v)
    if demos:
        msg+='\nEarlier examples:\n'+'\n'.join('Request: '+d['q']+'\nCall:\n'+render(d['call'].split(' | '),v)for d in demos)
    return msg+end
class Decoder(choose.grammar.Decoder):
    def __init__(self,bank,v):
        self.grammar=None;self.bank=bank;self.v=v
    def init(self,tr):
        if self.grammar is not None:return
        eos=tr.eos_token_id;all_obj=sorted(lib.vocabulary())
        nls=tr.encode('\n',add_special_tokens=False);assert len(nls)==1
        words=sorted(set(self.bank)|set(all_obj))
        encode=dict(zip(words,tr(words,add_special_tokens=False).input_ids,strict=True))
        links=collections.defaultdict(set);seen=set()
        # The same underlying routine and two public names are permitted in either order.
        for vals in itertools.product(sorted(self.bank),all_obj,all_obj):
            seq=[]
            for j,p in enumerate(PERM[self.v]):
                if j:seq.extend(nls)
                seq.extend(encode[vals[p]])
            assert len(seq)<CAP and eos not in seq
            seq=tuple(seq)+(eos,)
            for i,z in enumerate(seq):links[seq[:i]].add(z)
            seen.add(seq)
        assert len(seen)==108**2*len(self.bank)
        self.grammar={k:tuple(sorted(z))for k,z in links.items()}
def grammar_check(tr,bank):
    nums={}
    names=sorted(lib.vocabulary())
    values=list(itertools.product(sorted(bank),names,names))
    tokens={k:v for k,v in zip(sorted(set(names)|set(bank)),tr(sorted(set(names)|set(bank)),add_special_tokens=False).input_ids,strict=True)}
    nl=tr.encode('\n',add_special_tokens=False)
    assert len(nl)==1
    for form in FORMS:
        engine=Decoder(bank,form);engine.init(tr)
        log=[]
        for start in range(0,len(values),1024):
            y=values[start:start+1024]
            text=[render(u,form)for u in y]
            encoded=tr(text,add_special_tokens=False).input_ids
            for seq,x,u in zip(encoded,text,y,strict=True):
                p,q,r=PERM[form]
                assert seq==tokens[u[p]]+nl+tokens[u[q]]+nl+tokens[u[r]]
                assert interpret(x,bank,form)==' | '.join(u)
                assert tr.eos_token_id in engine.grammar[tuple(seq)]
                log.append(len(seq))
        nums[form]=dict(calls=len(values),prefixes=len(engine.grammar),lengths=hx(log),longest=max(log)+1)
    assert nums['F']['lengths']==nums['L']['lengths']
    return nums
@functools.lru_cache(None)
def source(s,i):
    if i:
        xs,near,bank,_=original.base(s,i)
        batches=[[k for k,x,y,b in step]for step in paired.schedule(s,i)]
    else:
        a=fit.config('olmo7',s,'VX')
        chosen,n=fit.allocation(a,0);assert not n and len(chosen)==64
        second={x['case']:x['second']for x in fit.released(s,0)}
        bank,mem,_=fit.state(s,0)
        xs=[dict(x,q=second[x['key']])if b else x for x,b in chosen]
        near=[choose.rank(x,[y for y in mem if original.valid(x,[y])],'L')for x in xs]
        perm=sorted(range(64),key=lambda j:hx([fit.SEED,'shuffle',0,0,j]))
        batches=[perm[j:j+4]for j in range(0,64,4)]
    assert len(xs)==(128 if i else 64)
    assert all(original.valid(x,q)and len(q)==3 for x,q in zip(xs,near,strict=True))
    assert sorted(itertools.chain.from_iterable(batches))==list(range(len(xs)))
    return xs,near,bank,batches
def name(j,v,h):return str(j)+'-'+v+h
def encode(tr,s,i):
    xs,near,bank,batches=source(s,i)
    samples=[]
    for j,x in enumerate(xs):
        for v in FORMS:
            target=render(x['call'].split(' | '),v);assert interpret(target,bank,v)==x['call']
            for h in 'DR':
                samples.append((name(j,v,h),message(x,bank,near[j]if h=='R'else[],v),target))
    table=cold.encoded(tr,samples)
    names=sorted(bank)
    start=dict(zip(names,tr(names,add_special_tokens=False).input_ids,strict=True))
    roles={}
    for j,x in enumerate(xs):
        code=x['call'].split(' | ')[0];ids=start[code];m=len(ids)
        for h in 'DR':
            k,z=name(j,'F',h),name(j,'L',h)
            _,x1,y1=table[k];_,x2,y2=table[z]
            assert collections.Counter(x1)==collections.Counter(x2)
            assert collections.Counter(y1)==collections.Counter(y2)
            assert y1[:m]==y2[-1-m:-1]==ids
            assert y1[-1]==y2[-1]==tr.eos_token_id and m>0
            roles[k]=tuple(range(m));roles[z]=tuple(range(len(y2)-1-m,len(y2)-1))
        assert all(table[name(j,v,'D')][2]==table[name(j,v,'R')][2]for v in FORMS)
    steps=[]
    for batch in batches:
        keys=[name(j,v,h)for j in batch for v in FORMS for h in 'DR']
        steps.append(sorted(keys,key=lambda u:hx(['format823',i,u])))
    assert all(len(step)==16 for step in steps)and sorted(itertools.chain.from_iterable(steps))==sorted(table)
    return table,steps,roles
def allocate(a,i,encoded):
    table,steps,pos=encoded
    xs,near,bank,batches=source(a.order,i)
    totals=collections.Counter();info={}
    for j,x in enumerate(xs):
        new=x['at']==i
        for v in FORMS:
            treatment=TREAT[a.copy][FORMS.index(v)]
            for h in 'DR':
                k=name(j,v,h);n=len(table[k][2]);m=len(pos[k]);shown=h=='R'
                arm={'+':'A','-':'M','0':'B'}[treatment]
                orig=credit.plan(x['key'],m,n,not new,shown,arm)
                weights=[orig[0]if u in pos[k]else orig[m]for u in range(n)]
                assert sorted(weights)==sorted(orig)and math.isclose(sum(weights),n)
                g=4*int(not new)+2*int(shown)
                groups=[g+int(u not in pos[k])for u in range(n)]
                info[k]=(weights,groups)
            assert all(math.isclose(q+r,2.)for q,r in zip(info[name(j,v,'D')][0],info[name(j,v,'R')][0],strict=True))
    for step in steps:totals.update(t.batchcost([table[k]for k in step]))
    assert totals['n']==len(table)==4*len(xs)
    sums=loss.classify(*loss.weights(info,list(itertools.chain.from_iterable(steps))))
    assert sum(sums['size'])==totals['out']and math.isclose(sum(sums['mass']),totals['out'])
    budget=dict(copy=a.copy,release=i+1,inputs=totals['inp'],outputs=totals['out'],padded=totals['padded'],
         steps=len(steps),features=hx(table),order=hx(steps),support=hx(pos),supervision=hx(info),
         mass=sums['mass'],size=sums['size'],n_zero=sums['zero'],near=hx([[z['key']for z in block]for block in near]))
    return budget,info
def episodes(s,i,v):
    bank,mem,_=fit.state(s,i)
    _,_,other,_,near,index=ref.material(s,i)
    assert other==bank
    available={q['key']:q for q in mem}
    route={};msgs={}
    for row in ref.entries(s,i):
        k=row['case'];assert k not in available
        x=dict(key=k,q=row['q'],places=data.scene(row['obs']))
        demos=[available[j]for j in near[k]]
        path={}
        for h in 'DR':
            q=message(x,bank,demos if h=='R'else[],v);b=hx(q)
            assert msgs.setdefault(b,q)==q
            path[h]=b
        route[k]=path
    assert len(route)==84*(i+1)and set(msgs)=={k for p in route.values()for k in p.values()}
    return msgs,route,bank,index
def serving(msgs,route,index,widths):
    return dict(msgs=hx(msgs),route=hx(route),index=index,inputs=sum(widths.values()),maxlen=max(widths.values()),sizes=hx(widths))
def main(m,orders):
    tic=time.monotonic();tr=panel.FixedSize(t.tokenizer(m))
    last=fit.state(orders[0],5)[0]
    grams=grammar_check(tr,last)
    print(m,grams,round(time.monotonic()-tic,2),flush=True)
    for s in orders:
        a=config(m,s,'B');sig=pins(a)
        assert set(fit.state(s,5)[0])==set(last)
        run=[];tests={}
        for i in range(6):
            enc=encode(tr,s,i);plans={};masks={}
            for v in ARMS if i else'B':
                b=config(m,s,v);plans[v],masks[v]=allocate(b,i,enc)
                for k in ('features','order','inputs','outputs','padded','steps','support','size','near'):assert plans[v][k]==plans['B'][k]
            run.append(plans)
            if i:
                for k in masks['A']:
                    v=k.split('-')[-1][0]
                    for p,q in (('A','M'),('P','Q')):
                        assert all(abs(w+z-2)<1e-10 for w,z in zip(masks[p][k][0],masks[q][k][0],strict=True))
                    assert masks['A'][k]==masks['P'if v=='F'else'Q'][k]
                    assert masks['M'][k]==masks['Q'if v=='F'else'P'][k]
                doc={};ids={}
                for v in FORMS:
                    msg,paths,bank,index=episodes(s,i,v)
                    seq={k:gen.prepare(tr,q)for k,q in msg.items()}
                    ids[v]={k:{h:collections.Counter(seq[u])for h,u in a.items()}for k,a in paths.items()}
                    doc[v]=serving(msg,paths,index,{k:len(u)for k,u in seq.items()})
                    assert doc[v]['maxlen']+CAP<=3950
                assert ids['F']==ids['L']
                tests[str(i)]=doc
            print('checked',m,s,i,plans['B']['inputs'],plans['B']['outputs'],round(time.monotonic()-tic,2),flush=True)
        tr.check();assert pins(a)==sig
        print('verified',put(loc(m,s),dict(job=os.environ['SLURM_JOB_ID'],pins=sig,grammar=grams,training=run,serving=tests)),flush=True)
if __name__=='__main__':os.umask(0o077);main(*sys.argv[1:])
