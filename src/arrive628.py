"""Cold start translation into a growing repertoire. Same public names, no semantic mask."""
import sqlite3,sys,os,time,itertools,collections,functools,math
import cold625 as cold
import syntax605 as grammar
from cold625 import ROOT,Path,hx,sha,put,load,lib,t,data,lang,panel,NS,cur
from play626 import gen
OUT=ROOT/'results/program/628'
DOC=ROOT/'notes/628_pre.md'
K=(0,1,2,3,4,8,16,32)
CAP=24
def config(m,src,decoder):
    a=cold.config(m,'C')
    assert src.isdigit()and decoder in ('syntax','open')
    a.src=src;a.decoder=decoder
    return a
def pins(a):
    sig=cold.pins(a)
    for k in (DOC,Path(__file__),Path(cold.__file__),Path(grammar.__file__),Path(gen.__file__),ROOT/'src/play626.py'):
        sig['files'][str(k.resolve().relative_to(ROOT))]=sha(k)
    return sig
def folder(a,j):return ROOT/'runs'/('_'.join(['arrive628',a.m,a.src,a.decoder,j]))
def dest(a):return OUT/a.m/a.src/a.decoder
@functools.lru_cache(None)
def stream(step):
    assert 0<=step<=116
    if not step:return []
    games=stream(step-1)+[cold.release('later/'+part+str(step))for part in 'AB']
    assert len(games)==2*step==len(set(r['case']for r in games))
    return games
@functools.lru_cache(None)
def earlier():return cold.prefix()
@functools.lru_cache(None)
def public():
    entries=cold.release('questions')
    assert len(entries)==120==len(set(r['case']for r in entries))
    return [dict(key=x['case'],q=x['q'],places=data.scene(x['obs']))for x in entries]
@functools.lru_cache(None)
def history(k,h):
    assert h in ('E','A','B','J')
    later=stream(k)
    warm=earlier()[0];first=sum(earlier(),[])
    early=lib.learn(warm)
    assert len(early)==4
    # A and B designate the two arrival queues, not an oracle label of a new request.
    extra=[]if h=='E'else later if h=='J'else later['AB'.index(h)::2]
    bank=lib.learn(warm+extra)
    assert set(early)<=set(bank)
    assert len(bank)==4+(k>=3)*(2 if h=='J'else int(h!='E'))
    memory=[z for g in first+later if(z:=cold.unit(g,bank))][-96:]
    assert len(memory)==96 and not {s['key']for s in memory}&{r['key']for r in public()}
    return bank,memory
def rank(q,pool,v):
    if v=='0':return []
    if v=='R':return sorted(pool,key=lambda s:hx([10628,'shuffle',q['key'],s['key']]))[:3]
    choices=data.neighbors(q['q'],pool,len(pool))
    if v=='L':return choices[:3]
    assert v=='U'
    out=[];seen=set()
    for z in choices:
        code=z['call'].split(' | ')[0]
        if code in seen:continue
        seen.add(code);out.append(z)
        if len(out)==3:return out
    raise AssertionError('too few different procedures')
def name(k,h,v):return str(k).zfill(3)+h+v
def conditions():
    for k in K:
        for h in ('JEAB'if k in (8,32)else'J'):
            for v in ('0LRU' if k>=3 else '0LR'):yield k,h,v
def queries(configurations=None):
    records={};prompts={};routes={};proof={};used={}
    for k,h,v in conditions()if configurations is None else configurations:
        arm=name(k,h,v)
        bank,pool=history(k,h)
        sig=hx(sorted(bank))
        prompts.setdefault(sig,{})
        if sig not in records:records[sig]=bank
        assert sorted(records[sig])==sorted(bank)
        routes[arm]={};examples={}
        for x in public():
            near=rank(x,pool,v)
            assert len(near)==3*(v!='0')and all(lib.decode(z['call'],bank)for z in near)
            msg=cold.message(x,bank,near)
            assert 'For looking at' not in msg.split('Available routines:')[0]
            code=hx(msg);index=prompts[sig]
            assert index.setdefault(code,msg)==msg
            routes[arm][x['key']]=code
            examples[x['key']]=[z['key']for z in near]
        used[arm]=examples
        proof[arm]=dict(installed=sig,evidence=hx(bank),n=len(bank),memory=hx(pool),selected=hx(examples),messages=hx(routes[arm]))
    assert len(routes)==len(proof)and sum(map(len,prompts.values()))==len({c for row in routes.values()for c in row.values()})
    return prompts,records,routes,used,dict(arms=proof,inference=hx(prompts),public=hx(public()))
class Decoder(grammar.Decoder):
    def __init__(self,bank):
        self.grammar=None;self.bank=bank
    def init(self,tr):
        if self.grammar is not None:return
        names=sorted(lib.vocabulary());eos=tr.eos_token_id
        it=(k+' | '+x+' | '+y for k,x,y in itertools.product(sorted(self.bank),names,names))
        links=collections.defaultdict(set);n=0;seen=set()
        while (values:=list(itertools.islice(it,2048))):
            encoded=tr(values,add_special_tokens=False).input_ids
            assert len(encoded)==len(values)
            for row in encoded:
                assert 0<len(row)<CAP and eos not in row
                seq=tuple(row)+(eos,)
                for i,z in enumerate(seq):links[seq[:i]].add(z)
                seen.add(seq);n+=1
        assert len(seen)==n==108*108*len(self.bank)
        self.grammar={k:tuple(sorted(z))for k,z in links.items()}
def materials(a):
    d,c,s=cold.approved(cold.config(a.m,'C'),a.src)
    path=cold.path(d,6);signature=sha(path)
    assert signature==c[6]['weights']
    return path,dict(seal=s,weights=signature)
def origin(a,j):
    d=folder(a,j);z=load(d/'sealed.json')
    assert z['job']==j and z['pins']==pins(a)and load(d/'args.json')==vars(a)
    assert z['code']==sha(d/'source.tar.gz')and z['env']==sha(d/'environment.json')and z['outputs']==sha(d/'outputs.json')
    env=load(d/'environment.json')
    assert env['seed']==a.seed and env['model']==load(ROOT/'env'/(a.m+'.json'))and env['rank']==a.rank and env['target']=='full'
    return d,z
def access(a):
    p=dest(a);q=p/'checked.json';w=load(q)
    d,z=origin(a,w['job'])
    assert sha(d/'sealed.json')==w['receipt']and sha(p/'lines.json')==w['decoded']
    assert z['actors']==materials(a)[1] and w['keys']==z['keys']
    return load(p/'lines.json'),w['keys'],sha(q)
def run(mode,*args):
    assert mode in ('ask','verify','check')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pins(a)
    messages,banks,routes,used,keys=queries()
    print('coverage',len(routes),sum(map(len,routes.values())),[len(y)for y in messages.values()],flush=True)
    for v in ('0','L','R'):
        assert all(routes[name(i,'J',v)]==routes[name(0,'J',v)]for i in (1,2))
    if mode=='check':
        tr=panel.FixedSize(t.tokenizer(a.m))
        for g,b in banks.items():
            dec=Decoder(b);dec.init(tr)
            assert all(len(gen.prepare(tr,x))+CAP<=3950 for x in messages[g].values())
        tr.check();print('aligned',hx(keys),flush=True);return
    model,refs=materials(a)
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        r.reset();loadweights(r,model);r.net.eval()
        raw={}
    else:
        d,z=origin(a,j)
        assert z['actors']==refs and z['keys']==keys
        raw=load(d/'outputs.json')
        tr=panel.FixedSize(t.tokenizer(a.m))
    bills={};lines={}
    for sig_,items in messages.items():
        bank=banks[sig_];engine=gen if a.decoder=='open'else Decoder(bank)
        if mode=='ask':raw[sig_]=engine.greedy(r,items,cap=CAP,budget=22528)
        else:
            assert set(raw[sig_])==set(items)
            for u,msg in items.items():
                x=raw[sig_][u];engine.check(tr,msg,x,CAP)
                text=gen.decoded(tr,x)
                if a.decoder=='syntax':assert lib.emit(lib.decode(text,bank))==text
                assert u not in lines
                lines[u]=dict(text=text,inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
        records=list(raw[sig_].values())
        bills[sig_]=dict(queries=len(records),inputs=sum(x['tokens']for x in records),outputs=sum(len(x['seq'])for x in records),
                  padded=sum(x['padded']for x in records),width=sum(x['decwidth']for x in records))
        print(mode,len(bank),len(items),round(time.monotonic()-tic,1),flush=True)
    assert sig==pins(a)and set(raw)==set(bills)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),
            actors=refs,keys=keys,bills=bills,outputs=put(d/'outputs.json',raw),seconds=time.monotonic()-tic)))
    else:
        tr.check();p=dest(a);p.mkdir(exist_ok=False,parents=True)
        assert bills==z['bills']and set(lines)=={k for r in routes.values()for k in r.values()}
        print('verified',put(p/'checked.json',dict(job=j,validator=job,keys=keys,receipt=sha(d/'sealed.json'),
            decoded=put(p/'lines.json',lines),seconds=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
