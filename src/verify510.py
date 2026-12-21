"""Independent replay of every deployment choice, including each rule and retrieval, before summary."""
from skill510 import *
from grid507 import table,suffix
import csv,contextlib,io,statistics
def load(p):return json.loads(p.read_text())
def origin(m,c,j):
    assert j.isdecimal()and m in MODELS and c in ('trained','frozen')
    return ROOT/'runs'/('use510_'+m+'_'+c+'_'+j)
def read(m,c,j,tr,bank):
    d=origin(m,c,j);doc=load(d/'complete.json')
    ids=load(d/'environment.json')
    assert doc['job']==j and ids['model']==load(ROOT/f'env/{m}.json')and ids['rank']==8 and ids['target']=='full'
    assert ids['seed']==10510 and ids['choices']==table(m)
    suffix(tr,m,ids['ids'])
    assert load(d/'args.json')==dict(m=m,change=c,k=10510,lr=.00005)
    pins=load(d/'hashes.json')
    assert pins=={p.name:sha(p)for p in [*inputs(m),ROOT/'src/lmcore.py']}
    assert all(sha(d/'code'/k)==v for k,v in pins.items())
    assert sha(d/'learning.json')==doc['learn'] and sha(d/'decision.jsonl')==doc['read']
    v=load(d/'learning.json');rows=practice(bank)
    assert v['bank']==hx(bank) and doc['practice']==hx(rows)
    assert hx(Rules(bank).recipe)==hx(v['rules'])
    assert len(v['batches'])==((len(rows)+15)//16 if c=='trained'else 0)
    train=0;pad=0
    for i,b in enumerate(v['batches']):
        a=rows[i*16:i*16+16]
        assert b['digest']==hx(a)and b['n']==len(a)and all(math.isfinite(b[k])for k in ['loss','norm'])
        toks=tr([render(tr,y[2])for y in a],add_special_tokens=False).input_ids
        assert b['tokens']==sum(map(len,toks))
        assert b['padded']==len(toks)*((max(map(len,toks))+7)//8*8)
        train+=b['tokens'];pad+=b['padded']
    assert doc['counts']['train']==train and doc['counts']['train_padded']==pad and doc['counts']['steps']==len(v['batches'])
    return d,doc
def step(game,mode,rec,mem,rules,tr):
    st,text=game.observe('F')
    op=rules.propose(game.env.goal,st,game.cmds)if mode in ('H','B')else None
    assert op==rec['rule']
    idx=[];out=rec['read']
    if op is not None:
        assert out is None and op['at']in st['allowed']
        action=op['at']
    else:
        if mode in ('M','B'):
            idx=list(mem.retrieve(game.env.goal,st['obs']))
            st,text=game.observe('F',mem.text(idx))
        assert out and len(tr.encode(render(tr,text),add_special_tokens=False))==out['tokens']
        assert out['tokens']<=out['padded']<=3500
        action=decide(st,out)
    assert rec['indices']==idx and rec['state']==st and rec['choice']==action
    game.move(st,action,out)
    game.logs[-1].update(indices=idx,rule=op)
def audit(m,c,j,g,cls,tr,bank,goals):
    model,d=read(m,c,j,tr,bank);mem=Verbal(bank);rules=Rules(bank)
    all_goals=set(goals);known=set(x['goal']for x in bank)
    data=[]
    with (model/'decision.jsonl').open()as f:
        for mode in NAMES:
            for t,s in cases(g):
                p,e=json.loads(next(f));assert p==mode
                game=Game(t,s,g,cls)
                for v in e['steps']:
                    assert not game.ended()
                    step(game,mode,v,mem,rules,tr)
                assert game.finish()==e
                rows=e['steps'];q=game.env.goal
                counts=dict(calls=sum(r['read']is not None for r in rows),high=len(rows),native=e['native'],
                            noops=sum(not any(r['info']['changed'])for r in rows),score=e['score'],
                            repeated=len(rows)-len(set((r['state']['obs'],r['action'])for r in rows)),
                            capped=int(not e['terminal']),overflow=sum(r['state']['total']>26 for r in rows),
                            memory=sum(bool(r['indices'])for r in rows),rules=sum(r['rule']is not None for r in rows),
                            tokens=sum((r['read']or{}).get('tokens',0)for r in rows),
                            padded=sum((r['read']or{}).get('padded',0)for r in rows))
                assert counts['high']==counts['calls']+counts['rules']
                x=dict(arm=c[:1].upper()+p,t=t,s=s,goal=q,group='success'if q in known else 'tried'if q in all_goals else 'new',
                     win=e['success'],**counts)
                data.append(x)
        assert not f.read().strip()
    assert sum(v['tokens']for v in data)==d['counts']['eval'] and sum(v['padded']for v in data)==d['counts']['eval_padded']
    return data,dict(manifest=sha(model/'complete.json'),**d)
def write(p,rows):
    with p.open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return sha(p)
def avg(rows,k):return statistics.mean(v[k]for v in rows)
def summarize(data):
    import numpy as np
    arms=list(dict.fromkeys(x['arm']for x in data))
    assert arms==[c+p for c in 'FT'for p in NAMES]
    fields=list(data[0]);summary=[];effects=[];levels=[]
    def cells(group,values):
        items={a:[v for v in values if v['arm']==a]for a in arms}
        keys=[(v['t'],v['s'],v['goal'])for v in items['FP']]
        assert len(keys)==len(set(keys))
        for a,rows in items.items():
            assert [(v['t'],v['s'],v['goal'])for v in rows]==keys
            summary.append(dict(group=group,arm=a,n=len(rows),wins=sum(v['win']for v in rows),
                **{k:avg(rows,k)for k in fields[fields.index('win'):]}))
        tags,inv=np.unique([k[0]for k in keys],return_inverse=True)
        W=np.eye(len(tags))[inv];rng=np.random.default_rng(10510)
        counts=rng.multinomial(len(tags),np.ones(len(tags))/len(tags),10000)
        for metric in ('win','tokens','calls','native','high','score'):
            vals={a:np.array([v[metric]for v in rows],dtype=float)for a,rows in items.items()}
            delta={}
            for c in 'FT':
                for x,y in ['MP','HP','BM','BH','BP']:
                    delta[c+x+'-'+c+y]=vals[c+x]-vals[c+y]
            for p in NAMES:delta['T'+p+'-F'+p]=vals['T'+p]-vals['F'+p]
            for a,b in ('MP','HP','BM','BH','BP'):
                delta['T-F_'+a+'-'+b]=delta['T'+a+'-T'+b]-delta['F'+a+'-F'+b]
            z=np.stack(list(delta.values()),axis=1)
            A=W.T@z
            B=counts@A/(counts@W.sum(0))[:,None]
            mi,ma=np.quantile(B,[.025,.975],axis=0)
            for i,(contrast,v)in enumerate(delta.items()):
                effects.append(dict(group=group,metric=metric,contrast=contrast,n=len(keys),levels=len(tags),
                    mean=v.mean(),low=mi[i],high=ma[i],positive=int((v>0).sum()),negative=int((v<0).sum())))
    cells('all',data)
    for tag in ['new','tried','success']:
        rows=[v for v in data if v['group']==tag]
        if rows:cells(tag,rows)
    for t in sorted(set(v['t']for v in data)):
        for a in arms:
            rows=[v for v in data if v['t']==t and v['arm']==a]
            levels.append(dict(level=t,arm=a,n=len(rows),**{k:avg(rows,k)for k in fields[fields.index('win'):]}))
    return summary,effects,levels
def run(m,j,k):
    from transformers import AutoTokenizer
    tic=time.monotonic();tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    bank,goals=history(m)
    reports=[];d=[]
    for c,job in [('frozen',j),('trained',k)]:
        # Reuse one installation of each pinned wheel, but instantiate fresh games.
        if not reports:
            ctx=world();g,cls=ctx.__enter__()
        with contextlib.redirect_stdout(io.StringIO()):
            res,meta=audit(m,c,job,g,cls,tr,bank,goals)
        print('verified',c,len(res),round(time.monotonic()-tic,1))
        reports.append(meta);d.extend(res)
    ctx.__exit__(None,None,None)
    totals,effects,levels=summarize(d)
    base=DEST/m;base.mkdir(exist_ok=True,parents=True)
    files={k:write(base/k,rs)for k,rs in [('episodes.csv',d),('summary.csv',totals),('contrasts.csv',effects),('levels.csv',levels)]}
    print(put(base/'graded.json',dict(reports=reports,files=files,grader=sha(Path(__file__)),wall=time.monotonic()-tic,
             job=os.environ['SLURM_JOB_ID'])))
    print('aggregate',[(u['arm'],u['wins'])for u in totals if u['group']=='all'])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
