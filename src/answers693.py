"""End-of-service call scores and paired dialogue-cluster estimates for SGD deployment."""
import sqlite3,sys,os,re,json,math,itertools,functools,collections
import call690 as train
from call690 import ROOT,Path,hx,sha,put,load,src
from api689 import split,seq,released,canonical
import group690 as group
import trend564 as tr
from trend564 import np,write
OUT=ROOT/'results/program/693'
METRICS=('joint','method','arguments','valid','declared','eos','latest','copy','inputs','outputs','strict')
def obj(pairs):
    x=dict(pairs)
    if len(x)!=len(pairs):raise ValueError('repeated keys')
    return x
def score(p,g,allowed):
    s=p['text'].strip();head=re.match(r'([A-Za-z_][A-Za-z0-9_]*)\b',s)
    op=head[1]if head else ''
    args=None
    if p['stopped']and not p['special']and head and re.match(r'^[ \t]+[{]',s[head.end():]):
        try:
            x=json.loads(s[head.end():].strip(),object_pairs_hook=obj)
            if type(x)==dict and all(type(v)==str for v in x.values()):args=x
        except (ValueError,RecursionError):pass
    good=int(op==g['method'])
    right=int(args==g['args'])
    valid=bool(op and args is not None)
    return op,args,dict(method=good,arguments=right,valid=int(valid),joint=right*good,
        declared=int(op in allowed),eos=int(p['stopped']),strict=int(valid and s==canonical(g)))
def test():
    g=dict(method='Flight',args=dict(city='Rome',n='5'))
    allowed=['Flight','Train']
    for s,stop,m,y,z in [
       (canonical(g),True,1,1,1),('Flight { "n" : "5", "city": "Rome"} ',True,1,1,1),
       ('Flight {"n":"6","n":"5","city":"Rome"}',True,1,0,0),('Flight {"n":5,"city":"Rome"}',True,1,0,0),
       ('Flight {"n":"5","city":"rome"}',True,1,0,1),(canonical(g),False,1,0,0),
       ('Train {"n":"5","city":"Rome"}',True,0,0,1),('Flight(',False,1,0,0),('FlightX {}',True,0,0,1),
       ('Flight {}\\nBad',True,1,0,0),('flight {}',True,0,0,1),('Flight{}',True,1,0,0),('',True,0,0,0)]:
        _,__,r=score(dict(text=s,stopped=stop,special=False),g,allowed)
        assert (r['method'],r['joint'],r['valid'])==(m,y,z)
@functools.lru_cache(None)
def outcomes(o):
    allmethods=collections.defaultdict(set);history={};tape={};queries={}
    for s in seq(o):
        modes={r['name']for r in released(s,'schema')}
        for n in modes:allmethods[n].add(s)
        history[s]={canonical(x)for x in released(s,'fit')}
        for t in released(s,'public'):queries[t['key']]=t
        for g in split.fetch('truth',s):
            assert g['key']not in tape and g['method']in modes and g['source']==s
            tape[g['key']]=g
    assert set(tape)==set(queries)and len(tape)==520
    return allmethods,history,queries,tape
def extract(b,o,cell):
    a=train.config('olmo'+b,o,cell)
    readings,z,receipt=train.access(a)
    assert len(readings)==8
    allmethods,history,queries,tape=outcomes(o)
    rows=[];budget=[];sequence=seq(o)
    for i,(resp,fees)in enumerate(zip(readings,z['bills'],strict=True)):
        flags=fees['train']
        budget.append(dict(flags,model=b,order=o,job=z['job'],**{'read_'+k:v for k,v in fees['ask'].items()}))
        shown=sequence[:i+1]
        permitted={k for k,v in allmethods.items()if v.intersection(shown)}
        latest={m for m in permitted if shown[-1]in allmethods[m]}
        ever=set.union(*(history[s]for s in shown))
        before=set.union(*(history[s]for s in shown[:-1]))if i else set()
        archive={y['key']:canonical(y)for y in src.state(o,i)[3]}
        expected={k for k,g in tape.items()if i==7 or g['source']==shown[-1]}
        assert set(resp['routes'])==expected
        for k,r in resp['routes'].items():
            g=tape[k];s=g['source'];query=queries[k];p=resp['proposals'][r['prompt']]
            assert r['age']==i and g['method']in permitted
            pred,args,m=score(p,g,permitted)
            expected_call=canonical(g)
            obtained=canonical(dict(method=pred,args=args))if args is not None else ''
            source=sequence.index(s)
            for panel in (['arrive']if i==source else [])+(['end']if i==7 else []):
                rows.append(dict(model=b,order=o,policy=cell,panel=panel,at=i+1,source=source+1,service=s,dialogue=query['dialogue'],
                     decision=k,first=int(query['first']),goal=g['method'],guess=pred,gap=int(bool(g['gap'])),
                     ambiguous=int(len(allmethods[g['method']])>1),same=int(expected_call in history[s]),
                     repeat=int(expected_call in ever),from_earlier=int(expected_call in before),new=int(s==shown[-1]),
                     repeated_schema=int(any(g['method']in {z['name']for z in released(t,'schema')}for t in sequence[:source])),
                     latest=int(pred in latest),input_id=p['digest'],inputs=p['inputs'],outputs=p['outputs'],
                     copy=int(obtained in [archive[k]for k in r['examples']]),**m))
    assert len(rows)==1040
    for label in ['arrive','end']:
        subset=[r for r in rows if r['panel']==label]
        assert len({r['decision']for r in subset})==520 and len({r['dialogue']for r in subset})==256
        assert sum(r['first']for r in subset)==256 and sum(r['same']for r in subset)==51
    return rows,budget,dict(id=receipt,job=z['job'])
def groupings(x):
    keys=['all','first'if x['first']else 'later','seen'if x['repeat']else 'novel','shared'if x['ambiguous']else 'unique']
    if not x['same']:keys.append('new_within')
    if not x['gap']:keys.append('complete')
    if x['panel']=='end':keys.append('newest'if x['new']else 'earlier')
    if x['ambiguous']:keys.append('second_hotel'if x['repeated_schema']else 'first_hotel')
    return keys
def draws(s,keys):
    # Each group can have a different set of eligible dialogues. Canonical keys couple all schedules on the main panel.
    n=len(keys)
    seed=int(hx([10693,s,keys])[:15],16)
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=tr.K).astype(float)/n
def aggregate(b,orders,arms,rows,pairs):
    raw=collections.defaultdict(lambda:collections.defaultdict(list))
    diag={};scores=[];effects=[];case_counts=[];breakdown=[]
    for q in rows:
        cell=(q['order'],q['policy'],q['dialogue'],q['decision'])
        for key in groupings(q):
            sign=(q['panel'],key)
            raw[sign][q['order'],q['service'],q['dialogue'],q['policy']].append(q)
    for (panel,label),grouped in raw.items():
        cells=sorted(set((o,s,k)for o,s,k,v in grouped))
        assert len(grouped)==len(cells)*len(arms)
        svc=collections.defaultdict(set)
        per=collections.defaultdict(list);seen=collections.defaultdict(list)
        for o,s,k in cells:
            svc[o,s].add(k)
            for v in arms:
                item=grouped[o,s,k,v]
                vals=np.asarray([[r[m]for m in METRICS]for r in item],dtype=float)
                per[o,s,k,v]=vals.mean(0)
                seen[v].extend(vals)
        block={};counts={};orderset=collections.defaultdict(list)
        for (o,s),keys in sorted(svc.items()):
            ids=sorted(keys)
            matrix=np.asarray([[per[o,s,k,v]for v in arms]for k in ids])
            assert matrix.shape==(len(ids),len(arms),len(METRICS))
            block[o,s]=(ids,matrix)
            n=sum(len(grouped[o,s,k,arms[0]])for k in ids)
            counts[o,s]=n
            orderset[o].append(s)
            for v,c in zip(arms,matrix.mean(0),strict=True):
                breakdown.append(dict(model=b,panel=panel,subset=label,order=o,service=s,policy=v,n=n,dialogues=len(ids),
                                      **dict(zip(METRICS,c))))
        assert set(orderset)==set(orders)
        if label in ('all','first','complete','unique','new_within'):
            for s in set(s for o,s in svc):assert len({tuple(block[o,s][0])for o in orders})==1
        if label=='all':
            assert all(len(t)==32 for t in svc.values())and sum(counts.values())==520*len(orders)
        order_stats={o:np.stack([block[o,s][1].mean(0)for s in orderset[o]]).mean(0)for o in orders}
        value=np.stack(list(order_stats.values())).mean(0)
        base=dict(model=b,panel=panel,subset=label,orders=orders,distinct_dialogues=len(set(k for o,s,k in cells)),
                 dialogues=len(cells),calls=sum(counts.values()),services=len({s for o,s in groupset(grouped)}))
        for j,v in enumerate(arms):
            assert len(seen[v])==sum(counts.values())
            micro=np.stack(seen[v]).mean(0)
            scores.append(dict(**base,policy=v,**dict(zip(METRICS,value[j])),micro_joint=micro[0],micro_method=micro[1]))
        # Block estimates at the dialogue level. The paired sample uses the same repeated rows for common eligible panels.
        if not pairs:continue
        fields=['joint','method','arguments','valid','latest','inputs','outputs']
        ix=[METRICS.index(f)for f in fields]
        weights={};boot=np.zeros((tr.K,len(arms),len(ix)))
        for (o,s),(keys,mat)in block.items():
            tag=s,tuple(keys)
            if tag not in weights:weights[tag]=draws(s,keys)
            mean=(weights[tag]@mat[:,:,ix].reshape(len(keys),-1)).reshape(tr.K,len(arms),len(ix))
            boot+=mean/(len(orders)*len(orderset[o]))
        services=sorted({s for o,s in svc})
        jk=[]
        for drop in services:
            if any(set(orderset[o])=={drop}for o in orders):continue
            jk.append(np.mean([np.mean([block[o,s][1].mean(0)for s in orderset[o]if s!=drop],axis=0)for o in orders],axis=0))
        for a,b0 in pairs:
            l=arms.index(a);r=arms.index(b0)
            lo,hi=np.quantile(boot[:,l,:]-boot[:,r,:],[.025,.975],axis=0)
            for j,(m,tx)in enumerate(zip(fields,ix,strict=True)):
                leave=[x[l,tx]-x[r,tx]for x in jk]
                by={('order'+o):order_stats[o][l,tx]-order_stats[o][r,tx]for o in orders}
                effects.append(dict(**base,contrast=a+'-'+b0,metric=m,delta=value[l,tx]-value[r,tx],lo=lo[j],hi=hi[j],
                   min_drop=min(leave,default=''),max_drop=max(leave,default=''),**by))
    return dict(means=scores,effects=effects,strata=breakdown)
def groupset(grouped):return set((o,s)for o,s,k,v in grouped)
def contrasts(arms):
    specs=['M A','M N','N A','M P','M S','P S','M2 A2','MF AF','L T','L M','T A','M2 M','MF M','A2 A','AF A','N P','N S']
    return [tuple(p.split())for p in specs if set(p.split())<=set(arms)]
def main(b,orders,*studies):
    test()
    assert b in ('1','7')and 1<=len(set(orders))==len(orders)and set(orders)<=set('12345')
    arms=sum([list(group.GROUPS[study])for study in studies],[])
    assert len(arms)==len(set(arms))
    rows=[];budgets=[];evidence={};pairing={};deploy={}
    for o in orders:
        for cell in arms:
            data,bills,ref=extract(b,o,cell)
            evidence[o+cell]=ref;rows.extend(data);budgets.extend(bills)
            for fee in bills:
                if cell in ('P','S'):continue
                k=o,src.config('olmo'+b,o,cell).sample,fee['stage']
                sig={f:fee[f]for f in ('steps','archive','registry','admitted','old','outputs','schedule','targets')}
                assert pairing.setdefault(k,sig)==sig
            for x in data:
                if cell=='N':continue
                key=(o,x['decision'],x['panel'],'ex'if cell in('L','T')else 'plain')
                assert deploy.setdefault(key,x['input_id'])==x['input_id']
            print(o,cell,len(rows),flush=True)
    findings=aggregate(b,orders,arms,rows,contrasts(arms))
    target=OUT/b/orders/'_'.join(studies);target.mkdir(exist_ok=False,parents=True)
    files={name:write(target/(name+'.csv'),records)for name,records in dict(cases=rows,budgets=budgets,**findings).items()}
    sig={p.name:sha(p)for p in map(Path,[__file__,train.__file__,tr.__file__,group.__file__,src.__file__])}
    print('verified',put(target/'checked.json',dict(files=files,code=sig,job=os.environ['SLURM_JOB_ID'],evidence=evidence,resamples=tr.K)))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['test']:test();print('parser OK')
    else:main(*sys.argv[1:])
