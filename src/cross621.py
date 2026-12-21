"""Same release of retrieval examples across four previously verified readers, before any rollout."""
import sqlite3,os,sys,collections,itertools,time
import mix620 as mix
import syntax605 as syntax
from mix620 import ROOT,Path,hx,put,sha,load,ask,lib,data,fits,t,panel,lang,NS
from ask599 import gen,CAP
OUT=ROOT/'results/program/621'
READERS='DTXY'
LEVELS=('00','HH','HT','TH','TT','RH','RT')
def config(m,clean,w,jdecoder):
    a=mix.conf(m,clean)
    assert w.isdigit()and jdecoder in ('open','syntax')
    a.mixed=w;a.decoder=jdecoder
    return a
def pins(a):
    z=mix.pins(a)
    for p in (Path(mix.__file__),Path(__file__),Path(syntax.__file__),syntax.DOC,syntax.OUT/a.m/'syntax.json'):
        z['files'][str(p.resolve().relative_to(ROOT))]=sha(p)
    return z
def folder(a,j):return ROOT/'runs'/('cross621_'+a.m+'_'+a.decoder+'_'+j)
def dest(a):return OUT/a.m/a.clean/a.mixed/a.decoder
def queries(a):
    bank,hist=data.verified()
    qs=data.evaluation()
    table={};ranked={}
    for lang_,v in [('H','D'),('T','T')]:
        stages=data.training(hist,a.m,v)
        pool=ask.store(stages,6);rows={r['key']:r for r in pool}
        assert len(pool)==len(rows)==96
        assert not set(rows)&{x['key']for x in qs}
        table[lang_]=rows
        ranked[lang_]={x['key']:[r['key']for r in data.neighbors(x['q'],pool)]for x in qs}
    assert list(table['H'])==list(table['T'])
    assert all(r['call']==table['T'][k]['call']for k,r in table['H'].items())
    ranked['R']={x['key']:sorted(table['H'],key=lambda k:hx([10621,'random',x['key'],k]))[:3]for x in qs}
    msgs={};stored={}
    for tag in LEVELS:
        r,v=tag
        z={}
        for x in qs:
            k=x['key']
            near=[table[v][i]for i in ranked[r][k]]if r!='0'else []
            assert len(near)==3*(r!='0')
            z[k]=data.message(x,bank,near)
        msgs[tag]=z;stored[tag]=hx(z)
    return msgs,dict(queries=stored,examples=hx(table),selections=hx(ranked),public=hx(qs)),ranked,table
def materials(a):
    training={};refs={}
    d,q,refs['clean']=fits.access(a.m,a.clean)
    e,w,refs['mixed']=mix.access(mix.conf(a.m,a.clean),a.mixed)
    for v in READERS:
        if v in 'DT':path=fits.path(d,v,6);expected=q[v+'6']
        else:path=mix.path(e,v,6);expected=w[v+'6']
        assert sha(path)==expected['weights']
        training[v]=path
        refs[v]=expected['weights']
    return training,refs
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
    return load(p/'lines.json'),sha(q)
def run(mode,*args):
    assert mode in ('ask','verify')
    job=os.environ['SLURM_JOB_ID'];tic=time.monotonic()
    if mode=='verify':j,*args=args
    else:j=job
    a=config(*args);sig=pins(a)
    engine=gen if a.decoder=='open'else syntax.Decoder(a.m)
    messages,keys,_,_=queries(a)
    actors,refs=materials(a)
    if mode=='ask':
        import torch
        from schoollm import loadweights
        d=folder(a,j);d.mkdir(exist_ok=False,parents=True)
        code=panel.snapshot(d,sig);put(d/'args.json',vars(a))
        torch.set_num_threads(2);torch.backends.cuda.enable_cudnn_sdp(False)
        r=t.actor(a.m,d,a.seed,a.lr);tr=r.tok
        raw={}
    else:
        d,z=origin(a,j)
        assert z['actors']==refs and z['keys']==keys
        raw=load(d/'outputs.json')
        tr=panel.FixedSize(t.tokenizer(a.m))
    bills={};lines={}
    for v in READERS:
        if mode=='ask':
            r.reset();loadweights(r,actors[v]);r.net.eval()
        for label,items in messages.items():
            key=v+label
            if mode=='ask':raw[key]=engine.greedy(r,items,cap=CAP,budget=22528)
            else:
                bucket=lines[key]={}
                assert set(raw[key])==set(items)
                for u,msg in items.items():
                    x=raw[key][u];engine.check(tr,msg,x,CAP)
                    bucket[u]=dict(text=gen.decoded(tr,x),inputs=x['tokens'],outputs=len(x['seq']),digest=x['digest'])
            records=list(raw[key].values())
            assert len(records)==120
            bills[key]=dict(queries=len(records),inputs=sum(x['tokens']for x in records),outputs=sum(len(x['seq'])for x in records),
                  padded=sum(x['padded']for x in records),width=sum(x['decwidth']for x in records))
        print(mode,v,len(messages)*120,round(time.monotonic()-tic,1),flush=True)
    assert sig==pins(a) and set(raw)==set(bills)
    if mode=='ask':
        print('sealed',put(d/'sealed.json',dict(job=j,pins=sig,code=code,env=sha(d/'environment.json'),actors=refs,keys=keys,bills=bills,
                outputs=put(d/'outputs.json',raw),seconds=time.monotonic()-tic)))
    else:
        tr.check()
        assert z['bills']==bills and len(lines)==28
        for tag,items in messages.items():
            for k in items:assert len({lines[v+tag][k]['digest']for v in READERS})==1
        p=dest(a);p.mkdir(exist_ok=False,parents=True)
        print('verified',put(p/'checked.json',dict(job=j,validator=job,receipt=sha(d/'sealed.json'),decoded=put(p/'lines.json',lines),
            keys=keys,seconds=time.monotonic()-tic)))
        assert access(a)[0]==lines
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
