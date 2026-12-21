"""Independent SQL aggregation of memberships and temporal coverage from 699 training files."""
import sqlite3,sys,os,hashlib,json,csv
from pathlib import Path
R=Path(__file__).resolve().parents[1]
D=R/'results/program/699'
A=R/'external/cl-code/evo698/train'
O=R/'results/program/700'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(f):
    with (D/(f+'.csv')).open()as h:return list(csv.DictReader(h))
def run():
    proof=json.loads((D/'verified.json').read_text())
    assert all(sha(D/(key+'.csv'))==v for key,v in proof['artifacts'].items())
    db=sqlite3.connect(':memory:')
    db.executescript("""
    create table exposed(d,s,tool,unique(d,s,tool));
    create table used(d,s,tid,tool);
    create table jobs(d,s,tid primary key,utterance unique);
    """)
    for p in sorted(A.glob('*.jsonl')):
        d,n=p.stem.rsplit('_',1);s=int(n)
        assert sha(p)==proof['sources'][f'eog/{d}/v{s}/train.jsonl']
        with p.open()as f:
            for row in map(json.loads,f):
                assert row['split']=='train'and row['domain']==d and row['version']=='v'+n
                key=row['task_id'];u=' '.join(row['user_prompt'].casefold().split())
                db.execute('insert into jobs values(?,?,?,?)',(d,s,key,u))
                db.executemany('insert or ignore into exposed values(?,?,?)',[(d,s,x)for x in row['cummulative_tools']])
                db.executemany('insert into used values(?,?,?,?)',[(d,s,key,x)for x in row['oracle_tools']])
    db.executescript("""
    create view annotations as select d,s,tid,tool,count(*) as times from used group by d,s,tid,tool;
    create view ages as
      select a.*, (select min(s) from exposed as b where b.d=a.d and b.tool=a.tool) as introduced,
        (select min(s) from used as b where b.d=a.d and b.tool=a.tool) as used_at
      from annotations as a;
    create table skills as
      select d,s,tid,count(*) as required, sum(introduced=s) as recent,sum(introduced<s) as prior,
        sum(used_at<s) as witnessed, sum(times-1) as duplicate, max(times) as multiplicity,
        (select count(*) from exposed as e where e.d=a.d and e.s=a.s) as width
      from ages as a group by d,s,tid;
    """)
    results=[]
    for d in ['all',*sorted({r['domain']for r in get('stages')})]:
        for take,mode in [('1','all'),('s=1','first'),('s>1','later')]:
            row=db.execute("""select count(*),sum(required),sum(recent),sum(prior),sum(witnessed),sum(recent>0 and prior>0),
                 sum(duplicate),sum(duplicate>0),max(multiplicity),sum(required>10),sum(required>16),sum(required>5),
                 sum(prior>0 and witnessed=prior),sum(witnessed>0),sum(width),sum(recent=1)
                 from skills where (d=? or ?='all') and """+take,(d,d)).fetchone()
            out=dict(zip('n length new old witnessed mixed duplicate_target repeated max_times over10 over16 over5 all_old_seen seen width single_new'.split(),row,strict=True))
            [other]=[q for q in get('counts')if q['domain']==d and q['mode']==mode]
            for k in 'n length new old witnessed mixed duplicate_target width'.split():assert out[k]==int(other[k]),(d,mode,k)
            assert out['seen']==int(other['any_witnessed'])
            results.append(dict(domain=d,mode=mode,**out))
    for z in get('stages'):
        assert z['paper_n']==z['n']and z['paper_width']==z['width']and z['lost']=='0'and z['sets']==z['orders']=='1'
        assert z['n']==z['eligible']and z['old_only']=='0'
    assert db.execute('select count(*)from jobs').fetchone()==(194,)
    assert db.execute('select count(*)from skills').fetchone()==(194,)
    assert db.execute('select count(*)from ages where introduced is null or s<introduced or s<used_at').fetchone()==(0,)
    O.mkdir(exist_ok=False,parents=True)
    path=O/'by_domain.csv'
    with path.open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    with (O/'verified.json').open('x')as f:
        json.dump(dict(sqlite=sqlite3.sqlite_version,job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),
                       source=sha(D/'verified.json'),table=sha(path)),f,indent=1)
    print('checked',results[:3])
if __name__=='__main__':
    os.umask(0o077);run()

