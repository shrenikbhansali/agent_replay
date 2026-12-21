"""Recreate the public context of every free-text action and replay in an independent simulator process."""
from open526 import *
from verify519 import load,pool,metrics,summarize,write,choices,ALPHA
from procedure519 import play
def confirm(m,j):
    from transformers import AutoTokenizer
    k=panels()['bank'];d=ROOT/'runs'/(name(m)+'_'+j)
    rec=load(d/'complete.json')
    assert rec['job']==j and rec['model']==m and rec['pins']==pins526()
    assert rec['trace']==sha(d/'history.jsonl')and rec['n']==len(k)==120 and rec['groups']==hx(k)
    assert load(d/'args.json')==dict(m=m,seed=10526,tag='bank',limit=24)
    assert load(d/'hashes.json')=={f.name:sha(f)for f in files()}
    assert all(sha(d/'code'/f.name)==sha(f)for f in files())
    env=load(d/'environment.json')
    assert env['model']==load(ROOT/f'env/{m}.json')and env['rank']==8 and env['seed']==10526
    assert env['target']=='full'and env['choices']==choices(m)and env['ids']==ALPHA['ids'][m]
    tr=AutoTokenizer.from_pretrained(str(ROOT/'models'/m),trust_remote_code=False,local_files_only=True)
    from seal511 import FixedSize
    return d,rec,k,FixedSize(tr)
def replay(rows,tr):
    def select(need):
        ans={};tokens={}
        for i,g in need.items():
            step=rows[i]['decisions'][len(g.moves)]
            v=step['rec'];q=msg(g)
            tokens[i]=list(range(v['tokens']))
            ans[i]=dec(check(tr,q,v),v)
        for ks in groups(tokens,24,24576):
            assert all(ans[k]['rec']['padded']==len(tokens[ks[-1]])for k in ks)
            assert all(ans[k]['rec']['decwidth']==max(len(ans[i]['rec']['seq'])for i in ks)for k in ks)
        return ans
    return select
def extra(key,r):
    reads=[x['rec']for x in r['decisions']]
    cmds=[x[0]for x in r['moves']]
    return dict(**metrics(key,r,'open'),decode=sum(len(v['seq'])for v in reads),decode_padded=sum(v['decwidth']for v in reads),
         full24=sum(len(v['seq'])==24 for v in reads),stuck=sum(int(a==b)for a,b in zip(cmds,cmds[1:])),
         distinct=len(set(cmds)),empty=sum(a=='invalid 526'for a in cmds))
def run(m,j):
    tic=time.monotonic()
    d,rec,keys,tr=confirm(m,j);rows=[]
    with pool(3,keys)as c,(d/'history.jsonl').open()as f:
        for j0 in range(0,len(keys),24):
            batch=keys[j0:j0+24];original=[]
            for k in batch:
                h,v,r=json.loads(next(f));assert h==hx(k)and v=='direct'
                original.append(r)
            new=play(batch,c,'direct',replay(original,tr))
            assert hx(new)==hx(original)
            rows.extend(extra(k,r)for k,r in zip(batch,new))
            print('checked',j0,len(rows),round(time.monotonic()-tic,2),flush=True)
        assert not f.read().strip()
    tr.check()
    dest=OUT/m;dest.mkdir(exist_ok=False,parents=True)
    totals=summarize(rows)
    report={k:write(dest/k,v)for k,v in [('summary.csv',totals),('episodes.csv',rows)]}
    print('done',put(dest/'graded.json',dict(grader=sha(Path(__file__)),source=sha(d/'complete.json'),
         helper=sha(ROOT/'src/verify519.py'),files=report,origin=j,model=m,job=os.environ['SLURM_JOB_ID'],
         time=time.monotonic()-tic,workers=c.stats)))
    print('cached vocab',tr.calls,tr.bound,tr.original,sha(ROOT/'src/seal511.py'))
    print('total',totals[0])
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])

