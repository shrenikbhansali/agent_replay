"""Before analyzing a reader, reproduce every observed transition from a fresh actor-blind reset."""
from grid507 import *
def folder(m,j):
    if m=='hash':return HERE/'hash'
    assert m in MODELS and str(j).isnumeric()
    return ROOT/'runs'/('grid507_'+m+'_'+str(j))
def locked(m,j):
    path=folder(m,j);entry=path/'complete.json'
    d=json.loads(entry.read_text())
    assert d['model']==m and d['job']==str(j)and d['pins']==commitments()
    assert d['source']==sha(path/'decisions.jsonl')
    assert d['count']==448 and d['modes']==(['N']if m=='hash'else['N','F'])
    tr=None
    if m!='hash':
        from transformers import AutoTokenizer
        assert json.loads((path/'args.json').read_text())==dict(m=m,k=10507,lr=.00005)
        x=json.loads((path/'environment.json').read_text())
        assert x['model']==json.loads((ROOT/f'env/{m}.json').read_text())
        assert x['seed']==10507 and x['rank']==8 and x['target']=='full'and x['choices']==table(m)
        doc=json.loads((path/'hashes.json').read_text())
        assert doc=={f.name:sha(f)for f in [*sources(),ROOT/'src/lmcore.py']}
        assert all(sha(path/'code'/k)==v for k,v in doc.items())
        tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
        suffix(tr,m,x['ids'])
    return path,d,tr
def checked(m,j):
    path,d,tr=locked(m,j)
    with world()as (g,cls), (path/'decisions.jsonl').open()as f:
        records=[]
        for mode in d['modes']:
            for t,s in episodes(g):
                a,e=json.loads(next(f));assert a==mode
                game=Game(t,s,g,cls)
                for r in e['steps']:
                    assert not game.ended()
                    z,msg=game.observe(mode)
                    assert r['state']==z
                    row=r['read']
                    if m!='hash':
                        text=render(tr,msg);n=len(tr.encode(text,add_special_tokens=False))
                        assert row['tokens']==n and n<=row['padded']<=3500
                    else:assert row is None
                    b=decide(z,row)
                    game.move(z,b,row)
                assert game.finish()==e
                records.append((mode,e))
        assert not f.read().strip()
    return records,sha(path/'complete.json')
def summaries(entries):
    assert entries
    n=len(entries);winner=[x for x in entries if x['success']]
    rr=[p for e in entries for p in e['steps']]
    return dict(n=n,wins=len(winner),successful_families=len(set(e['level']for e in winner)),
        successful_goals=len(set(e['goal']for e in winner)),goals=len(set(e['goal']for e in entries)),
        success=len(winner)/n,score=statistics.mean(e['score']for e in entries),
        terminated=sum(e['terminal']for e in entries),truncations=sum(e['truncated']for e in entries),
        high=len(rr),native=sum(x['native']for x in entries),win_steps=sum(len(e['steps'])for e in winner),
        noop=sum(not p['info']['actions'] or not any(p['info']['changed'])for p in rr),
        repeats=len(rr)-sum(len(set((p['state']['obs'],p['action'])for p in e['steps']))for e in entries),
        restricted=sum(len(p['state']['allowed'])<len(p['state']['menu'])for p in rr),
        overflow=sum(p['state']['total']>26 for p in rr),maxmenu=max(p['state']['total']for p in rr),
        tokens=sum((p['read']or{}).get('tokens',0) for p in rr),padded=sum((p['read']or{}).get('padded',0) for p in rr))
def run(m,j):
    import csv
    tic=time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):rows,receipt=checked(m,j)
    groups=collections.defaultdict(list);g=[];stats={};paired={}
    for v,e in rows:
        groups[v,'all'].append(e);groups[v,e['level']].append(e)
    for (v,t),es in groups.items():
        a=summaries(es);g.append(dict(policy=v,level=t,**a))
        if t=='all':stats[v]=a
    if m!='hash':
        x=groups['N','all'];y=groups['F','all']
        assert [(e['level'],e['seed'])for e in x]==[(e['level'],e['seed'])for e in y]
        for a,b in zip(x,y):
            assert a['steps'][0]['state']==b['steps'][0]['state']
        paired=dict(rescues=sum(b['success']>a['success']for a,b in zip(x,y)),
           harms=sum(b['success']<a['success']for a,b in zip(x,y)),
           first_diff=sum(b['steps'][0]['choice']!=a['steps'][0]['choice']for a,b in zip(x,y)))
    dest=HERE/m;dest.mkdir(parents=True,exist_ok=True)
    with (dest/'levels.csv').open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(g[0]));writer.writeheader();writer.writerows(g)
    z=dict(stats=stats,pairs=paired,agent=str(j),receipt=receipt,verifier=sha(Path(__file__)),manifest=sha(dest/'levels.csv'),
           wall=time.monotonic()-tic,job=os.environ['SLURM_JOB_ID'])
    print(put(dest/'report.json',z));print(stats,paired)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
