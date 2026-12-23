"""Exchange actions only at identical histories of the same collector with/without help."""
import os,sqlite3,sys,collections,math
from pathlib import Path
import collect1198 as g
from collect1198 import a,b,hx,VIEWS,ROOT,sha,load,freeze
PLAN=ROOT/'notes/1199_pre.md'
OUT=ROOT/'results/program/1199'
INDEX=OUT/'inventory.json'
def sources():
    files=[Path(__file__),PLAN,g.INDEX,Path(a.log.p.__file__),Path(b.b.__file__)]
    return {**g.sources(),**{str(f.relative_to(ROOT)):sha(f)for f in files}}
def alf(row):
    points=[]
    for sid,(intro,hist,menu),cmd,i in a.u.make_examples([row],False):
        step=row['steps'][i]
        assert step['cmd']==cmd and step['menu']==menu and cmd in menu
        dest=a.log.p.choice('memory',a.log.p.public(intro,hist))
        key=hx([row['key'],i,row['steps'][:i],step['obs'],menu])
        sug='go to '+dest if dest else None
        points.append(dict(sid=sid,step=i,state=key,content=hx([intro,hist,menu]),target=cmd,verb=cmd.split(' ')[0],
                           offer=bool(sug),legal=bool(sug and sug in menu),agreement=cmd==sug,advice=hx(sug)))
    return points
def shop(row):
    points=[]
    for k,i in enumerate(b.schedule(row,'common')):
        cmds=row['cmds'][:i];views=row['views'][:i+1]
        x=b.b.observation(row['goal'],cmds,views)
        sug=b.w.click(x['suggestion'])if x['suggestion']else None
        cmd=row['cmds'][i];assert row['legal'][i]
        choices={b.w.click(z).lower()for z in views[-1][1]['clickables']}
        legal=bool(sug and sug.lower()in choices)
        key=hx([row['id'],row['goal'],i,cmds,views])
        if sug:assert cmd.lower()in choices or cmd.lower().startswith('search[')and views[-1][1]['has_search_bar']
        points.append(dict(sid=row['id']+'_'+str(k),step=i,state=key,content=hx([x,b.b.present(x,True),b.b.present(x,False)]),
                     target=cmd,verb=cmd.partition('[')[0],offer=bool(sug),legal=legal,agreement=cmd.lower()==sug,advice=hx(sug)))
    return points
def prepare(env,donor,arm):
    rows,cnt=g.pair(env,donor,arm,'common')
    packed={};eligible=set();summary=collections.Counter();sessions=set();states=set();sig={}
    for v in VIEWS:
        points=[p for row in rows[v]for p in (alf if env=='alf'else shop)(row)]
        packed[v]={p['sid']:p for p in points}
        assert len(packed[v])==len(points)==cnt['shared']*(8 if env=='alf'else 10)
    assert list(packed['none'])==list(packed['cue'])
    for sid,x in packed['none'].items():
        y=packed['cue'][sid]
        if x['state']!=y['state']:continue
        assert all(x[k]==y[k]for k in ('step','content','offer','legal','advice'))
        summary['identical']+=1
        if x['target']==y['target']:continue
        summary['different']+=1
        if not (y['agreement']and not x['agreement']):continue
        assert x['offer']and y['legal']
        eligible.add(sid);sessions.add(sid.rsplit('_',1)[0]);states.add(x['state'])
        sig[sid]=[x['state'],hx(x['target']),hx(y['target'])]
        summary['first'if x['step']==0 else 'later']+=1
    rec=load(g.INDEX)['panels']['/'.join([env,donor,arm,'common'])]
    assert rec['record']==cnt and len(eligible)<=rec['aligned']['helped_follows']
    stats=dict(n=len(points),shared=cnt['shared'],eligible=len(eligible),sessions=len(sessions),states=len(states),
               counts=summary,positions=hx(sorted(eligible)),fingerprint=hx(sig))
    return packed,eligible,stats
def choose(env,donor,arm,view,seed,method):
    packed,eligible,stats=prepare(env,donor,arm)
    assert stats==load(INDEX)['inventory']['/'.join([env,donor,arm])]
    table=packed[view]
    assert eligible
    deviations=collections.Counter()
    if method in ('swap','hide'):chosen=eligible
    elif method in ('first','later'):chosen={i for i in eligible if (table[i]['step']==0)==(method=='first')}
    elif method in ('half','quarter'):
        order=sorted({table[i]['state']for i in eligible},key=lambda k:hx([1199,seed,k]))
        n=math.ceil(len(order)/(2 if method=='half'else 4))
        chosen={i for i in eligible if table[i]['state']in order[:n]}
    else:
        others={i for i,r in table.items()if r['offer']}-eligible
        assert len(others)>=len(eligible)
        if method=='random':
            chosen=set(sorted(others,key=lambda i:hx([1199,'random',seed,i]))[:len(eligible)])
        else:
            assert method=='matched'
            def feats(k):
                x=table[k]
                return x['agreement'],x['verb'],x['step']==0,k.rsplit('_',1)[1],x['legal']
            order=sorted(others,key=lambda i:hx([1199,'matching',seed,i]))
            features={i:feats(i)for i in order};chosen=set()
            for i in sorted(eligible,key=lambda i:hx([1199,'match',seed,i])):
                def cost(j):return tuple(x!=y for x,y in zip(feats(i),features[j],strict=True))
                j=min((j for j in order if j not in chosen),key=cost)
                chosen.add(j)
                for k,miss in zip(('agreement','verb','first','position','legal'),cost(j),strict=True):
                    deviations[k]+=int(miss)
    assert chosen and all(table[k]['offer']for k in chosen)
    return chosen,packed,dict(selection=hx(sorted(chosen)),count=len(chosen),inventory=stats,residual=deviations,
                              decisions=len({table[k]['state']for k in chosen}))
def inventory():
    lock=sources();inv={}
    for env,donors in g.DONORS.items():
        for d in donors:
            for arm in ('A','I'):
                k='/'.join([env,d,arm]);x,y,stat=prepare(env,d,arm)
                print(k,stat['eligible'],stat['states'],stat['sessions'],dict(stat['counts']),flush=True)
                inv[k]=stat
    assert lock==sources()
    freeze(INDEX,dict(job=os.environ['SLURM_JOB_ID'],sources=lock,inventory=inv))
if __name__=='__main__':inventory()
