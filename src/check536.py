"""Rebuild sealed interactive games before summarizing any agent. No model or GPU required."""
import sqlite3,statistics
from interact536 import *
from seal511 import FixedSize
from record531 import read as acquire
from home519 import ALPHA,choices
SOURCE=Path(__file__)
def origin(a,job,token):
    p=root(a,job);r=load(p/'complete.json')
    assert r['job']==job and load(p/'args.json')==vars(a)
    assert r['pins']==pins(a.domain,a.m)and sha(p/'rollouts.jsonl')==r['traces']
    assert weights(a,token)[1]==r['training']
    if a.m!='fixed':
        assert load(p/'hashes.json')=={k.name:sha(k)for k in files(a.m)}
        assert all(sha(p/'code'/k.name)==sha(k)for k in files(a.m))
        env=load(p/'environment.json')
        assert env['seed']==a.seed and env['rank']==8 and env['target']=='full'
        assert env['model']==load(ROOT/f'env/{a.m}.json')and env['choices']==choices(a.m)and env['ids']==ALPHA['ids'][a.m]
    return p,r
def recorded(tr,rows):
    def checkbatch(req,t):
        out={}
        for i,(msg,cap)in req.items():
            rec=rows[i]['path'][t]['reader']
            assert set(rec)=={'seq','tokens','digest','padded','decwidth'}
            out[i]=(rec,check(tr,msg,rec,cap))
        return out
    return checkbatch
def measure(domain,k,history,mode,membership):
    z=history['path'];n=len(z)
    assert n<=LIMIT[domain]
    auto=[v for v in z if v['rule']is not None];model=[v for v in z if v['reader']is not None]
    recs=[v['reader']for v in model]
    assert all(v['reader']is None and v['legal']and not v['examples']for v in auto)
    assert not auto or mode in 'HB'
    assert all(not v['examples']or mode in 'MB'for v in z)
    mem=[v for v in z if v['examples']]
    t=lambda vs:len({(v['before'],v['cmd'])for v in vs})
    def repeated(rows):
        count=set();a=eff=0
        for v in rows:
            pair=v['before'],v['cmd']
            if pair in count:a+=1;eff+=v['same']
            count.add(pair)
        return a,eff
    repeat,stuck=repeated(z)
    group,room=home.parts(k)if domain=='home'else(k[0],k[1])if domain=='grid'else('shop',0)
    sig=history['mission']
    win=history['win'];cap=LIMIT[domain]
    meta=dict(case=hx(k),mission=sig,initial=history['first'],family=group,room=room,mode=mode,
            new=int(sig not in membership[0]),unseen_success=int(sig not in membership[1]))
    stats=dict(win=win,reward=history['score'],ended=int(history['end']),steps=n,charged=n if win else cap,
        area=win*(cap+1-n)/cap,native=sum(v['native']for v in z),calls=len(recs),automated=len(auto),
        repeated=repeat,stuck=stuck,auto_repeat=len(auto)-t(auto),invalid=sum(1-v['legal']for v in z),
        no_change=sum(v['same']for v in z),auto_same=sum(v['same']for v in auto),
        reader_same=sum(v['same']for v in model),distinct=len(set(v['cmd']for v in z)),retrievals=len(mem),
        examples=sum(len(v['examples'])for v in mem),tokens=sum(row['tokens']for row in recs),
        decode=sum(len(row['seq'])for row in recs),padded=sum(row['padded']for row in recs),
        decwidth=sum(row['decwidth']for row in recs),at5=int(win and n<=5),at10=int(win and n<=10),at15=int(win and n<=15))
    return dict(**meta,**stats)
def save(p,rows):
    with p.open('x')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(p)
def summarize(rows,modes):
    score=list(rows[0])[list(rows[0]).index('win'):]
    out=[]
    for m in modes:
        allrows=[r for r in rows if r['mode']==m]
        groups={'all':allrows}
        for k in ['new','unseen_success']:groups[k]=[r for r in allrows if r[k]]
        for f in sorted(set(r['family']for r in allrows)):groups['family/'+f]=[r for r in allrows if r['family']==f]
        for tag,x in groups.items():
            if not x:continue
            out.append(dict(mode=m,group=tag,n=len(x),wins=sum(v['win']for v in x),
                **{k:statistics.mean(r[k]for r in x)for k in score}))
    return out
def run(job,*args):
    start=time.monotonic()
    a=options(*args);domain=a.domain
    tr=None if a.m=='fixed'else FixedSize(tokenizer(a.m))
    p,doc=origin(a,job,tr);bank,rules=archive(domain);mem=Memory(bank)
    prev=acquire(domain)
    old={e['case']for e in prev};assert len(old)==len(prev)
    membership=({hx(e['goal'])for e in prev},{hx(e['goal'])for e in bank})
    table=[];first={};outcomes={}
    with environment(domain)as(env,keys),(p/'rollouts.jsonl').open()as f:
        assert len(set(keys))==len(keys)and doc['order']==hx(keys)and not old & set(map(hx,keys))
        for mode in a.modes:
            for offset,block in slices(keys,domain):
                sealed=[]
                for k in block:
                    v,x=json.loads(next(f));assert v==mode and x['case']==hx(k)
                    sealed.append(x)
                verify=None if tr is None else recorded(tr,sealed)
                rebuilt=batch(env,block,mode,rules['program'],mem,tr,verify)
                assert hx(rebuilt)==hx(sealed)
                for k,x in zip(block,rebuilt):
                    sig=(x['mission'],x['first'])
                    assert sig==first.setdefault(k,sig)
                    one=measure(domain,k,x,mode,membership)
                    if tr is not None:assert one['calls']+one['automated']==one['steps']
                    table.append(one)
                print('checked',offset,mode,len(table),round(time.monotonic()-start,2),flush=True)
        assert not f.read().strip()
    if tr is not None:tr.check()
    assert len(table)==doc['episodes']==len(keys)*len(a.modes)
    assert sum(v['steps']for v in table)==doc['decisions']and sum(v['calls']for v in table)==doc['calls']
    if domain=='shop':
        assert env.w.summary['n']==len(table)and env.w.summary['actions']==doc['decisions']
        assert env.w.summary.get('settled',0)==sum(v['ended']for v in table)
    summary=summarize(table,a.modes)
    out=dest(a);out.mkdir(parents=True,exist_ok=False)
    files={name:save(out/name,data)for name,data in [('episodes.csv',table),('summary.csv',summary)]}
    print('verified',put(out/'graded.json',dict(grad=sha(SOURCE),verifier=sha(ROOT/'src/seal511.py'),
        files=files,job=os.environ['SLURM_JOB_ID'],source=job,report=sha(p/'complete.json'),n=len(table),
        frame=hx([[hx(k),*first[k]]for k in keys]),seconds=time.monotonic()-start)))
    for x in summary:
        if x['group']=='all':print('total',a.m,a.v,domain,x['mode'],*(round(x[k],4)for k in ('wins','n','reward','calls','automated','repeated','invalid')))
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

