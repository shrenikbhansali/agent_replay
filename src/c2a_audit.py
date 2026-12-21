"""Read the public run logs only. Reconstruct exact scalar outcomes across repeated tickets.

This is an observational diagnostic. A scalar predicate is not the original joint grade.
We do not run any code from a retrieved trace or use a model judge for these outcomes.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import time

ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'external'
BENCH=EXT/'c2a-bench'
RUNS=EXT/'c2a-bench-runs'
OUT=ROOT/'results'
DOMAINS=['redwood-inference','skyway-air']
SHA=['b0b72207838eaacb9d33a70f4f43db478f814033e5fd1b609e2e825a9e5242ca',
     'd0cc0d68cc757949c229e482a0566ca6bc624f536de728410ab439ca895583d3']
HASH={}
for d,h in zip((BENCH,RUNS),SHA):
    data=(d/'inventory.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()==h
    HASH.update({d/f['path']:f['sha256'] for f in json.loads(data)['files']})


def datafile(p):
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASH[p]:
        raise ValueError(f'file checksum mismatch {p}')
    if p.suffix=='.jsonl':return [json.loads(r) for r in raw.splitlines()]
    return json.loads(raw)


def read_seed():
    seed={}
    for key in ['approvals','refunds','credits','reimbursements']:
        seed[key]=datafile(BENCH/'skyway-air'/'seed'/f'{key}.json')
    return seed


def get_actual(r, test, stage, seed):
    """Reconstruct fields per server.py (c2a-bench ea5e5d7c). No grade or targets used."""
    ticket=test['ticket']
    state={f'tickets.{ticket}.{k}':v for k,v in (r.get('end') or {}).items()}
    for key, table in seed.items():
        for z in table:
            if z['stage']<=stage:
                for k,v in z.items():
                    state[f"{key}.{z['id']}.{k}"]=v
    for turn in r.get('runs') or []:
        for w in turn.get('writes') or []:
            if not isinstance(w.get('status'),int) or not 200<=w['status']<300: continue
            b=w.get('body') or {}
            if not isinstance(b,dict):continue
            path=w['path'].split('?')[0]
            if w.get('method')=='PATCH' and path==f'/tickets/{ticket}':
                # The public log only exports some ticket fields in "end".
                if 'incident_id' in b and 'incident_id' not in (r.get('end') or {}):
                    state['tickets.'+ticket+'.incident_id']=b['incident_id']
            if w.get('method')!='POST':continue
            if path in ('/credits','/reimbursements','/refunds'):
                bid=b['booking_id']
                if path=='/credits': key=f"credits.{bid}.{b['reason']}"
                elif path=='/reimbursements': key=f"reimbursements.{bid}.{b['kind']}"
                else:
                    key=f"refunds.{bid}.amount"
                    state[f'refunds.{bid}.method']=b['method']
                state[key]=round(state.get(key,0)+round(float(b['amount']),2),2)
            elif path=='/approvals':
                for k in ['booking_id','kind','amount']:
                    state[f"approvals.{b['ticket_id']}.{k}"]=b[k]
            elif re.fullmatch(r'/bookings/[^/]+/change',path):
                bid=path.split('/')[2]
                for k in ['to_flight','change_fee','fare_difference']:
                    v=b[k]
                    state[f'changes.{bid}.{k}']=v if k=='to_flight' else round(float(v),2)
    return state


def exact(test,excluded):
    checks={}
    for row in test['pass']:
        if row['check']!='expect':continue
        table,idx,k=row['field'].split('.')
        if table=='api_keys' or (table=='tickets' and idx!=test['ticket']):
            excluded['unobserved_'+table]+=1
            continue
        assert not row['list'] and len(row['value'])==1
        y=row['value'][0]
        value=json.loads(y) if row['json'] else y
        # Keep booking IDs exact. A repeated ticket can have a different stage-local ticket number.
        norm=f"{table}.{'ID' if idx==test['ticket'] else idx}.{k}"
        assert norm not in checks
        checks[norm]=(row['field'],value)
    return checks


def dump(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def collect(domain):
    tests=defaultdict(list)
    excluded=Counter()
    by_stage={}
    for s in range(6):
        by_stage[s]={}
        for test in datafile(BENCH/domain/f'stages/{s}/test.json'):
            assert test['id'] not in by_stage[s]
            by_stage[s][test['id']]=test
            tests[test['id']].append((s,test,exact(test,excluded)))
    seed=read_seed() if domain=='skyway-air' else {}
    tally=Counter()
    pairs=[]
    issues=[]
    logs=[]
    for row in datafile(RUNS/'data'/f'{domain}.jsonl'):
        run=row['id']
        base=dict(domain=domain,run=run,builder=row['builder']['model'],arch=row.get('architecture','default'))
        assert row['benchmark_inventory_sha256']==SHA[0]
        records={}
        for s in range(6):
            result=datafile(RUNS/domain/run/f'stages/{s}/results.json')
            tally['released']+=len(result)
            assert set(r['id'] for r in result)==set(by_stage[s])
            assert len(result)==len(by_stage[s])
            agg=next(a for a in row['scores'] if a['stage']==s)
            assert sum(r['passed'] for r in result)==agg['passed']
            for r in result:
                key=r['id']
                tr=bool(r.get('trace_available'))
                started=tr and bool(r.get('runs'))
                complete=tr and bool(r.get('end'))
                tally['no_trace']+=int(not tr)
                tally['no_start']+=int(not started)
                tally['crash']+=int(bool(r.get('crash')))
                tally['no_end']+=int(not complete)
                step=get_actual(r,by_stage[s][key],s,seed) if complete else {}
                records[(key,s)]=(step,r['passed'],tr,started,complete,bool(r['crash']))
                logs.append(dict(**base,ticket=key,stage=s,pass_full=int(r['passed']),trace=int(tr),
                                 started=int(started),end=int(complete),crash=int(bool(r['crash'])),
                                 calls=sum(len(q.get('calls') or []) for q in r.get('runs') or [])))
        for key,occ in tests.items():
            for s,task,checks in occ:
                act,passed,tr,started,complete,crash=records[key,s]
                if passed and complete:
                    for fld,(path,y) in checks.items():
                        tally['passed_checks']+=1
                        if act.get(path)!=y:
                            issues.append(dict(**base,ticket=key,stage=s,path=path,want=y,got=act.get(path)))
            for (a,old,x),(b,new,z) in zip(occ,occ[1:]):
                p,ok0,t0,s0,v0,c0=records[key,a]
                q,ok1,t1,s1,v1,c1=records[key,b]
                tally['all_pairs']+=1
                tally['oldonly']+=len(set(x)-set(z))
                tally['newonly']+=len(set(z)-set(x))
                for fld in sorted(set(x)&set(z)):
                    path0,y0=x[fld]; path1,y1=z[fld]
                    o0=p.get(path0)
                    o1=q.get(path1)
                    state='correct' if o1==y1 else ('stale' if o1==y0 else ('missing' if o1 is None else 'other'))
                    pairs.append(dict(**base,ticket=key,a=a,b=b,
                                      same_open=int(old['opening']==new['opening']),
                                      same_customer=int(old['customer']==new['customer']),
                                      same_brief=int(old['brief']==new['brief']),
                                      field=fld,y0=y0,y1=y1,out0=o0,out1=o1,
                                      change=int(y0!=y1),old_ok=int(o0==y0),new_ok=int(o1==y1),
                                      status=state,usable=int(v0 and v1),started=int(s0 and s1),crash=int(c0 or c1),
                                      full_before=int(ok0),full_after=int(ok1)))
    print(domain,len(tests),'recurring',sum(len(t)>1 for t in tests.values()),'exclusions per set',excluded)
    print('runs',tally,'inconsistencies',len(issues),issues[:2])
    return pairs,issues,logs


def main():
    start=time.monotonic()
    all_pairs=[]
    all_issues=[]
    logs=[]
    for domain in DOMAINS:
        pairs,issues,logs_d=collect(domain)
        all_pairs.extend(pairs); all_issues.extend(issues);logs.extend(logs_d)
    dump('c2a_pairs.csv',all_pairs)
    dump('c2a_tickets.csv',logs)
    (OUT/'c2a_mismatches.json').write_text(json.dumps(all_issues, indent=1)+'\n')
    summary=[]
    for d in DOMAINS+['both']:
        for label,select in [('all',lambda r:r['usable']),('clean',lambda r:r['usable'] and r['started'] and not r['crash']),
                             ('old_full',lambda r:r['usable'] and r['full_before']),
                             ('strict_identity',lambda r:r['usable'] and r['same_open'] and r['same_brief'] and r['same_customer'])]:
            for change in (1,0):
                cell=[r for r in all_pairs if r['change']==change and (d=='both' or r['domain']==d) and select(r)]
                z=[r for r in cell if r['old_ok']]
                c=Counter(r['status'] for r in z)
                errors=len(z)-c['correct']
                out=dict(domain=d,subset=label,change=change,pairs=len(cell),old_ok=len(z),tickets=len(set((r['domain'],r['ticket']) for r in z)),correct=c['correct'],stale=c['stale'],
                         other=c['other'],missing=c['missing'],err=errors,frac_neither=(c['other']+c['missing'])/errors if errors else None)
                summary.append(out)
                if label=='all' or d=='both':print(out)
    dump('c2a_summary.csv',summary)
    print('elapsed',time.monotonic()-start)
    if all_issues: print('Inspect mismatches before interpretation!')


if __name__=='__main__':
    main()
