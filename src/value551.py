"""Compare decisions against external actions at exactly the same historical states."""
import sqlite3,sys,os,collections,itertools,time
import mark550 as shadow
import case543 as store
from mark550 import ROOT,Path,hx,sha,put,load,t,core,source
from audit514 import write
import numpy as np
OUT=ROOT/'results/program/551'
PLAN=ROOT/'notes/551_pre.md'
MODES='HESD'
def files():
    return [Path(__file__),PLAN,ROOT/'src/mark550.py',shadow.PLAN,ROOT/'src/case543.py',
            ROOT/'src/induce534.py',ROOT/'src/collect548.py',ROOT/'src/audit514.py',ROOT/'src/interact536.py',
            *[source.folder(d,'T','I')/'verified.json'for d in source.frame.SHAPE],
            *[store.c.OUT/(d+'.json')for d in source.frame.SHAPE]]
def pins():return {str(p.relative_to(ROOT)):sha(p)for p in files()}
def prepare():
    tic=time.monotonic();out={}
    for d in source.frame.SHAPE:
        bank,doc=t.archive(d)
        mem=store.Memory(d,bank)
        prior={g['case']for g in bank}
        rows,origin=shadow.bank(d)
        assert not prior & set(g['case']for g in rows)
        data=[]
        for i,j,(q,obs,past,desc),cmd in store.prior(d,rows):
            x=core.state(obs,rows[i]['steps'][j]['menu'],0,False)
            same=core.describe(d,q,x,past)
            assert same==desc
            hit=store.c.propose(doc['program'],desc)
            h=hit['action']if hit else None
            vote=mem.retrieve(q,obs,past,desc)
            y=vote['action']if vote['conf']>=.8 and vote['support']>=3 else None
            ctrl=mem.retrieve(q,obs,past,desc,'independent')['action']if y is not None else None
            acts=dict(H=h,E=y,S=h or y,D=h or ctrl)
            rec={name:int(value==cmd)if value is not None else -1 for name,value in acts.items()}
            data.append(dict(i=i,j=j,id=hx([rows[i]['case'],j]),goal=hx(store.c.norm(q)),
                 actions={k:hx(v)if v else None for k,v in acts.items()},target=hx(cmd),**rec))
        out[d]=data
        print('checked',d,len(rows),len(data),[(mode,sum(v[mode]>=0 for v in data),sum(v[mode]>0 for v in data))
             for mode in MODES],round(time.monotonic()-tic,1),flush=True)
    print('done',put(OUT/'audit.json',dict(job=os.environ['SLURM_JOB_ID'],pins=pins(),rows=put(OUT/'states.json',out))))
def marked(m,v,draw):
    target=shadow.OUT/m/(v+draw)
    claim=load(target/'verify.json')
    assert claim['code']==sha(ROOT/'src/mark550.py')
    job=claim['origin'];src=ROOT/'runs'/f'shadow550_{m}_{v}_{draw}_{job}'
    assert claim['proof']==sha(src/'complete.json')and claim['records']==sha(target/'values.json')
    assert shadow.pins(m)==load(src/'hashes.json')==load(src/'complete.json')['pins']
    return load(target/'values.json'),sha(target/'verify.json')
def full(w,idx):
    return sum(all(w[j]for j in g)for _,g in itertools.groupby(range(len(w)),key=lambda j:idx[j]))
def evaluate(m,draw,arms):
    proof=load(OUT/'audit.json')
    assert proof['pins']==pins()and proof['rows']==sha(OUT/'states.json')
    book=load(OUT/'states.json');jobs={};table=[];diag=[];sensitivity=[];diff={}
    for v in arms:
        records,jobs[v]=marked(m,v,draw)
        for d,states in book.items():
            items=records[d];assert len(items)==len(states)
            assert all(r['id']==s['id']and r['correct']==int(s['target']==r['exposed'])for r,s in zip(items,states))
            def array(k):return np.asarray([x[k]for x in items])
            idx=[x['i']for x in states];assert sorted(idx)==idx and len(set(idx))==max(idx)+1
            n=len(items);w=array('correct');q=array('exact');content=array('content')
            ep=full(w,idx)
            diag.append(dict(d=d,model=m,arm=v,actions=n,traces=max(idx)+1,match=w.sum(),complete=ep,valid=array('valid').sum(),
                 exact=q.sum(),content=content.sum(),eos_disagree=(q!=w).sum(),command_disagree=(content!=w).sum(),
                 input=array('input').sum(),decode=array('generated').sum(),targets=array('n').sum(),
                 mean_probability=np.exp(array('lp')).mean(),mean_surprisal=-array('lp').mean()))
            for mode in MODES:
                b=np.asarray([x[mode]for x in states]);fire=b>=0
                pred=np.where(fire,b,w);gain=pred-w
                replaced=sum(bool(s['actions'][mode])and s['actions'][mode]!=x['exposed']for s,x in zip(states,items))
                assert sum(gain!=0)<=replaced<=sum(fire)
                diff[v,d,mode]=gain
                fixes=int((gain>0).sum());breaks=int((gain<0).sum())
                assert fixes-breaks==int(pred.sum()-w.sum())
                row=dict(d=d,arm=v,policy=mode,n=n,traces=max(idx)+1,triggered=fire.sum(),changed=replaced,
                       corrections=fixes,lost=breaks,net=fixes-breaks,delta=gain.mean(),actor=w.sum(),assisted=pred.sum(),
                       actor_on_fires=w[fire].sum(),automatic=(b>0).sum(),whole_actor=ep,whole_assisted=full(pred,idx),
                       delta_mode=np.where(fire,b-q,0).mean(),delta_soft=np.where(fire,b-np.exp(array('lp')),0).mean())
                table.append(row)
                if mode in 'HS':print(d,v,mode,n,fixes,breaks,round(100*gain.mean(),2),flush=True)
    if 'U'in arms and 'R'in arms:
        for d,states in book.items():
            for mode in MODES:
                ru=diff['R',d,mode]-diff['U',d,mode]
                fired=np.asarray([x[mode]>=0 for x in states])
                assert (abs(ru)<=fired).all()
                sensitivity.append(dict(d=d,policy=mode,n=len(ru),net=ru.sum(),delta=ru.mean(),
                  positive=(ru>0).sum(),negative=(ru<0).sum()))
    dest=OUT/m/('bank'+draw)/arms;dest.mkdir(parents=True,exist_ok=False)
    fs={name:write(dest/name,data)for name,data in [('changes.csv',table),('match.csv',diag),('paired.csv',sensitivity)]if data}
    print('done',put(dest/'receipt.json',dict(origin=sha(OUT/'audit.json'),records=jobs,files=fs,job=os.environ['SLURM_JOB_ID'])))
if __name__=='__main__':
    os.umask(0o077);{'table':prepare,'analyze':evaluate}[sys.argv[1]](*sys.argv[2:])
