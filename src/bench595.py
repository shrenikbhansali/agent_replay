"""Native game check of an inferred procedure inventory with separately provided arguments."""
import sqlite3,sys,time,os,collections,functools,contextlib
import library594 as lib
from library594 import ROOT,Path,put,hx,sha,load,audit,lang,lessons,wording,policy,panel,src,NS
OUT=ROOT/'results/program/595'
STRATEGIES=('hand','memory','hash')
def pins():
    return dict(src=sha(Path(__file__)),procedures=sha(lib.LOCK),bank=lib.pins())
def base(keys):
    a=panel.config('fixed','1','I','-','0','-','0','T','000')
    closed=panel.dest(a)/'graded.json'
    record=load(closed)
    assert record['config']==vars(a)
    raw=panel.loc(a,record['job'])
    assert record['source']==sha(raw/'complete.json')and load(raw/'complete.json')['file']==sha(raw/'games.jsonl')
    org={}
    with (raw/'games.jsonl').open()as f:
        for line in f:
            d,v,x=panel.json.loads(line)
            if d!='home':continue
            assert v=='000'and x['case']not in org
            org[x['case']]=x
    assert list(org)==list(map(hx,keys))
    return org,sha(closed)
def prepare():
    groups,desc=audit.enrolled()
    bank=lib.verified()
    records,_=audit.actions('initial')
    assert lib.learn(records)==bank
    mem=lib.remember(records)
    keys=groups['probe']
    assert set(map(hx,keys)).isdisjoint({r['case']for r in records})
    reference,stamp=base(keys)
    return keys,desc,bank,mem,reference,stamp
def check_reference(actual,old):
    assert actual['first']==old['first']and actual['mission']==old['mission']
    same=actual['win']==old['win']and actual['steps']==len(old['path'])
    same=same and all(all(a[k]==b[k]for k in a)for a,b in zip(actual['path'],old['path']))
    return same
def summarize(rows):
    return dict(n=len(rows),wins=sum(x['win']for x in rows),early=sum(x['win']for x in rows if x['steps']<=15),
                invalid=sum(x['invalid']for x in rows),steps=sum(x['steps']for x in rows),
                matched=sum(x['matched']for x in rows),ended=dict(collections.Counter(x['reason']for x in rows)))
def run(mode,*args):
    start=time.monotonic()
    assert mode in ('play','verify')
    job=os.environ['SLURM_JOB_ID'];origin=args[0]if mode=='verify'else job
    folder=OUT/origin;sig=pins()
    keys,desc,bank,memory,reference,stamp=prepare()
    if mode=='verify':
        receipt=load(folder/'closed.json')
        assert receipt['job']==origin and receipt['pins']==sig and receipt['file']==sha(folder/'paths.json')
        assert stamp==receipt['base']and hx(memory)==receipt['memory']
    records={}
    with lang.live_language('T')('home',keys)as env:
        for option in STRATEGIES:
            locator=lib.Locator(option,memory)
            tested=records[option]=[]
            for offset,block in lang.core.slices(keys,'home'):
                init=env.start(block)
                forms=[lib.oracle(desc[hx(k)],bank)for k in block]
                xs=lib.execute(env,block,init,forms,locator)
                for x,g in zip(xs,forms):
                    x['matched']=int(check_reference(x,reference[x['case']]))
                    x['form']=g
                    tested.append(x)
                print('checked',option,len(tested),round(time.monotonic()-start,2),flush=True)
            assert len(tested)==len(keys)
    assert sig==pins()
    if mode=='play':
        print('sealed',put(folder/'closed.json',dict(job=job,pins=sig,memory=hx(memory),base=stamp,
                  file=put(folder/'paths.json',records),seconds=time.monotonic()-start)))
    else:
        assert records==load(folder/'paths.json')
        summary={k:summarize(v)for k,v in records.items()}
        print('verified',put(OUT/'verified.json',dict(job=job,origin=origin,source=sha(folder/'closed.json'),
                  summary=summary,pins=sig,seconds=time.monotonic()-start)),summary)
if __name__=='__main__':
    os.umask(0o077);run(*sys.argv[1:])
