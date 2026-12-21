"""Deletion check for legal transformations in approved household histories. No new learning."""
import sqlite3,sys,time,os,collections,functools
import library594 as lib
from library594 import ROOT,Path,put,hx,sha,load,audit,lang,lessons,wording,policy,panel,src,NS,own
OUT=ROOT/'results/program/596'
DOC=ROOT/'notes/596_pre.md'
KINDS=('heat','cool','clean')
def pins():return dict(lib=lib.pins(),script=sha(Path(__file__)),doc=sha(DOC),rules=sha(lib.LOCK))
def evidence(ch):
    aid=collections.defaultdict(list);old=collections.defaultdict(list);slots=collections.defaultdict(list)
    if len(ch)==2:
        seq=audit.stream.route('olmo'+ch[0],'1','I',ch[1])
        for b in range(1,7):
            a,j,p=seq[b]
            f,q,meta,pin=own.unlock(a,j)
            assert pin==p
            for g in own.item(f,meta,'active')['home']:aid[g['case']].append(b)
            old_a,old_j,_=seq[b-1];d,_,prev,_=own.unlock(old_a,old_j)
            packet=own.item(d,prev,'packet')['home']
            rows={u['id']:u for u in packet['rows']}
            for k,r in rows.items():
                assert k==hx([r['case'],r['j']])
                if r['prior']:old[k].append(b)
            label=q/'update/selected.json'
            assert load(q/'complete.json')['update']==sha(q/'update/receipt.json')
            assert load(q/'update/receipt.json')['selected']==sha(label)
            selection=load(label)
            for prior in (0,1):
                for k in selection['home'+str(prior)]['keys']:
                    r=rows[k]
                    assert r['prior']==prior
                    slots[k].append([b,prior])
    return aid,old,slots
def verb(step):
    return (step['cmd'].split()or [''])[0]
def choices(groups,doc):
    allrows={};cohort={};counts={}
    for ch in ('initial','demo','7U','7G','1U','1G'):
        games,proof=audit.actions(ch)
        assert doc['history'][ch]==dict(histories=hx(games),refs=proof)
        live,past,slots=evidence(ch)
        singles=collections.defaultdict(list)
        selected=[]
        totals=collections.Counter()
        for pos,g in enumerate(games):
            totals['games']+=1
            if not g['approved']:continue
            totals['wins']+=1
            seq=g['steps']
            ids=[i for i,r in enumerate(seq)if r['legal']and verb(r)in KINDS]
            if not ids:continue
            totals['transformed']+=1
            allrows[ch,g['case']]=g
            if len(set(verb(seq[i])for i in ids))>=2:
                selected.append((pos,g,ids,'mixed'));totals['mixed']+=1
            elif len(ids)==1:singles[verb(seq[ids[0]])].append((pos,g,ids,'single'))
        for op,options in singles.items():
            selected.append(min(options,key=lambda x:hx([10596,ch,op,x[1]['case']])))
        counts[ch]=dict(totals)
        for pos,g,ids,group in selected:
            key=g['case'];seq=g['steps']
            d={}
            for i in ids:
                k=hx([key,i])
                d[str(i)]=dict(cmd=seq[i]['cmd'],op=verb(seq[i]),role=seq[i]['role'],prior=past[k],updates=slots[k])
            pat=' '.join(verb(x)for x in seq if x['legal']and verb(x)in KINDS+('take','use','move'))
            cohort[ch,key]=dict(channel=ch,case=key,kind=group,block=1+pos//96 if len(ch)==2 else None,
                    steps=d,memory=live[key],pattern=pat)
    return allrows,cohort,counts
def plan(episodes):
    jobs=[]
    for name,z in episodes.items():
        indices=list(map(int,z['steps']))
        jobs.append((name,'orig',[]))
        for j in indices:jobs.append((name,str(j),[j]))
        jobs.append((name,'all',indices))
    return jobs
def try_batch(jobs,rows,lookup,server):
    routes=[rows[ch,key]['steps']for (ch,key),kind,skip in jobs]
    moves=[[r for j,r in enumerate(q)if j not in jobs[i][2]]for i,q in enumerate(routes)]
    games=server.reset([lookup[k]for (_,k),_,_ in jobs])
    scripts=[[] for _ in jobs];done=[False]*len(jobs)
    for j in range(50):
        use={}
        for i,((ch,key),kind,skip)in enumerate(jobs):
            if done[i] or j>=len(moves[i]):continue
            obs,opt,end=games[i];r=moves[i][j]
            assert not end
            if kind=='orig':
                assert obs==r['obs']and opt==r['menu']and int(r['cmd']in opt)==r['legal']
            use[i]=r['cmd']
        if not use:break
        changed=server.step(use)
        for i,cmd in use.items():
            scripts[i].append([hx(games[i]),hx(cmd),int(cmd in games[i][1]),hx(changed[i])])
            done[i]=changed[i][2]
        games.update(changed)
    for i,(name,kind,skip)in enumerate(jobs):
        if kind=='orig':assert done[i] and len(scripts[i])==len(moves[i])
        yield name,kind,dict(win=int(done[i]),steps=len(scripts[i]),invalid=sum(1-r[2]for r in scripts[i]),digest=hx(scripts[i]))
def run():
    tic=time.monotonic();sig=pins()
    groups,desc=audit.enrolled();_,doc=audit.verified()
    lookup={hx(k):k for k in groups['warm']+groups['acquire']}
    rows,episodes,counts=choices(groups,doc)
    for name,z in episodes.items():
        assert z['case'] in lookup
        z['outcomes']={}
    actions=plan(episodes);print('enrolled',len(episodes),len(actions),flush=True)
    keys=list(dict.fromkeys(lookup[k]for _,k in episodes))
    with policy.pool(3,keys)as server:
        for j in range(0,len(actions),24):
            block=actions[j:j+24]
            for name,kind,result in try_batch(block,rows,lookup,server):
                assert kind not in episodes[name]['outcomes']
                episodes[name]['outcomes'][kind]=result
            print('replayed',j+len(block),len(actions),round(time.monotonic()-tic,1),flush=True)
    assert sig==pins()
    trips=sum(u['steps']for v in episodes.values()for u in v['outcomes'].values())
    print('verified',put(OUT/'verified.json',dict(pins=sig,job=os.environ['SLURM_JOB_ID'],coverage=counts,
             trajectories=put(OUT/'cases.json',list(episodes.values())),attempts=len(actions),actions=trips,seconds=time.monotonic()-tic)))
if __name__=='__main__':
    os.umask(0o077);run()
