"""Create future call streams without referencing the latent profiles during adaptation."""
from cl_calls import *
from cl_delta import roll
from cl_tool_screen import INVENTORY,norm,build
from collections import defaultdict,Counter
import numpy as np
RAW='bf242143929fbef4b279ac145d714871d433f26180ce820dc7dda78f8785b323'
NAMES="""Abel Adela Ada Aiko Anita Arlo Bella Ben Blake Brett Bruno Carmen Cara Carlo Cass Cassie Clara Cole Dale Dan Devon Dora Eli Elsa Evan Finn Flora Gabe Gwen Hank Hazel Hugo Iris Ivan Jade Jess Jo Jules Kai Kate Keira Leo Lisa Luca Max Maya Mika Mira Neil Nora Omar Oscar Owen Paula Quin Raya Rose Sam Seth Tara Tina Troy Vera Vic Wade Wes Zoe""".split()
ALT={
 'export_audio':(['clip_id','codec','quality'],[['wav','flac','mp3'],['low','medium','high']]),
 'set_alert':(['event_id','sound','interval'],[['muted','chime'],['hourly','daily','weekly']]),
 'print_poster':(['poster_id','paper'],[['matte','satin','glossy']]),
 'save_document':(['file_id','format','compression'],[['pdf','docx','txt'],['compact','uncompressed']])}
FRASES=('export the audio clip','set up this alert','print a poster','save my document')
PATTERNS=('Can you {} for me?','Please {}.','I would like you to {} now.','Could you {} as usual?',
          'Would you be able to {}?','I need you to {} today.','It would help if you could {}.',
          'Would you please go ahead and {}?','I am ready for you to {}.','When you have time, {} please.')
@lru_cache(None)
def inventory():
    assert sha(INVENTORY)==RAW
    return loads(INVENTORY)
def schemas():
    fresh={k:dict(fields=f,options=o) for k,(f,o)in ALT.items()}
    return {**{k:{v:z[v]for v in ['fields','options']}for k,z in inventory()['schema'].items()},**fresh}
def request_banks():
    texts=inventory()['text'];bank={}
    for i,k in enumerate(BASE):
        values=texts[k][:]
        roll('json call split 197',k).shuffle(values)
        assert len(values)>=32 and len({norm(x)for x in values})==len(values)
        bank[k]=dict(test=values[:8],probe=values[8:12],current=values[12:18],
                practice=values[18:24],primary=values[24:])
        bank[OTHER[i]]=dict(practice=[x.format(FRASES[i])for x in PATTERNS[:6]],
                  test=[x.format(FRASES[i])for x in PATTERNS[6:]])
    return bank
def historical(s):
    from scipy.optimize import linear_sum_assignment
    r=roll('197 profile order',s)
    x=inventory()['profiles'][:]
    r.shuffle(x)
    y=x[:];r.shuffle(y)
    cost=np.array([[int(any(a[k]==b[k]for k in BASE))for b in y]for a in x])
    row,col=linear_sum_assignment(cost)
    assert not cost[row,col].any()
    second=[y[i]for i in col]
    assert all(j==i for i,j in enumerate(row))
    assert sorted(map(fp,x))==sorted(map(fp,second))
    return [x,second]
def fictitious(s,period):
    rng=roll('197 schema practice',period,s)
    result=[{} for _ in range(B)]
    schema=schemas()
    for k,l in zip(BASE,OTHER):
        options=schema[k]['options']
        alt=schema[l]['options']
        assert list(map(len,options))==list(map(len,alt))
        grid=list(product(*[range(len(v))for v in options]))
        rng.shuffle(grid)
        settings=[grid[i%len(grid)]for i in range(B)]
        rng.shuffle(settings)
        for profile,combination in zip(result,settings):
            for t,vals in [(k,options),(l,alt)]:
                profile[t]=[names[i]for names,i in zip(vals,combination)]
    return result
def generate(s):
    bank=request_banks();spec=schemas()
    codes=roll('197 public ids',s).sample(range(100000,1000000),2400)
    names=NAMES[:];roll('197 callers',s).shuffle(names)
    assert len(set(names))>=3*B
    people={t:names[j*B:(j+1)*B]for j,t in enumerate(('primary','current','practice'))}
    initial=historical(s)
    second=fictitious(s,'current')
    third=fictitious(s,'practice')
    def create(i,key,mode,code,text,seed,alt=False):
        k=(OTHER if alt else BASE)[i]
        params=spec[k]['fields']
        rng=roll('197 overrides',seed)
        chosen={'implicit':[],'single':[rng.randrange(len(params)-1)],'explicit':range(len(params)-1)}[mode]
        force={params[j+1]:rng.choice(spec[k]['options'][j])for j in chosen}
        return dict(tool=k,key=params[0],item=str(code),text=text,override=force,kind=mode)
    def compile_stage(period,known):
        schedule=[];shuffle=[];accounts=people[period]
        for i,t in enumerate(BASE):
            pool=bank[t][period]
            for j in range(160):
                mode='implicit'if j<120 else 'single'if j<140 else 'explicit'
                seed=(s,period,t,j)
                ix=roll('197 request',seed).randrange(len(pool))
                oid=codes.pop()
                current=create(i,t,mode,oid,pool[ix],seed)
                shuffled=accounts[:];roll('197 reassign',seed).shuffle(shuffled)
                order=list(range(B));roll('197 demo order',seed).shuffle(order)
                def block(q,a,p):
                    return [[make_prompt(q,a[z]),compact(call(q,spec,p[z][q['tool']]))]for z in order]
                if period=='primary':
                    records={k:block(current,accounts,p)for k,p in enumerate(known)}
                else:
                    records={'stable':block(current,accounts,known),'shuffle':block(current,shuffled,known)}
                    if period=='practice':
                        fresh=create(i,t,mode,oid,bank[OTHER[i]]['practice'][ix],seed,True)
                        records['fresh']=block(fresh,accounts,known)
                        records['randomized']=block(fresh,shuffled,known)
                schedule.append(records)
        roll('197 blocks',s,period).shuffle(schedule)
        return {k:[row for block in schedule for row in block[k]]for k in schedule[0]}
    warm=compile_stage('primary',initial)
    miss=compile_stage('current',second)
    end=compile_stage('practice',third)
    records={'initial0':warm[0],'initial1':warm[1],'steady':miss['stable'],'shuffle':miss['shuffle'],
             'familiar':end['stable'],'permuted':end['shuffle'],'fresh':end['fresh'],'randomized':end['randomized']}
    queries=[];probes=[]
    for cohort in ('primary','current','familiar','fresh','probe'):
        names=people[{'primary':'primary','current':'current','familiar':'practice','fresh':'practice','probe':'primary'}[cohort]]
        for i,k in enumerate(BASE):
            alt=cohort=='fresh';key=OTHER[i] if alt else k
            texts=bank[key]['probe'if cohort=='probe'else 'test']
            variants=['implicit']*(8 if cohort=='primary'else 4)
            if cohort=='primary':variants+=['single']*4+['explicit']*4
            for j,mode in enumerate(variants):
                seed=(s,cohort,key,'test',j)
                q=create(i,key,mode,codes.pop(),texts[j%len(texts)],seed,alt)
                for u,user in enumerate(names):
                    row=dict(**q,cohort=cohort,user=u,name=user,prompt=make_prompt(q,user))
                    (probes if cohort=='probe'else queries).append(row)
    records.update(test=queries,probes=probes,schema=spec,truth=dict(initial=initial,second=second,third=third),people=people)
    return records
def verify(s,r):
    spec=r['schema']
    assert len(r['test'])==2240 and len(r['probes'])==320
    assert sum(len(candidates(q,spec))for q in r['probes'])==1920
    for q in r['test']+r['probes']:
        assert q['prompt']==make_prompt(q,q['name'])
        if q['cohort']!='primary':continue
        outputs=[call(q,spec,people[q['user']][q['tool']])for people in r['truth']['initial']]
        if q['kind']=='implicit':assert outputs[0]!=outputs[1]
        elif q['kind']=='explicit':assert outputs[0]==outputs[1]
        for out in outputs:assert execute(q,spec,compact(out))==out
    def ids(x):return {t[0].split('\nSelected ')[1].split('\n')[0].split(': ')[1]for t in x}
    groups=[ids(r[k])for k in ('initial0','steady','familiar')]+[{q['item']for q in r['test']+r['probes']}]
    assert list(map(len,groups))==[640,640,640,128]
    assert len(set.union(*groups))==sum(map(len,groups))
    counts={}
    for u,v in [('initial0','initial1'),('steady','shuffle'),('familiar','permuted'),('fresh','randomized')]:
        x,y=r[u],r[v]
        assert len(x)==len(y)==STEPS*B
        for j in range(0,len(x),B):
            aa,ab=zip(*x[j:j+B]);ba,bb=zip(*y[j:j+B])
            assert len(set(aa))==len(set(ba))==B and set(aa)==set(ba)
            assert len(set(t.split('\nRequest: ')[-1]for t in aa))==1
            if u=='initial0':assert aa==ba and sorted(ab)==sorted(bb)
            else:assert ab==bb
        counts[u]=sum(a!=b for a,b in zip(x,y))
        assert counts[u]>0
    assert len({n for part in r['people'].values()for n in part})==3*B
    return counts
def write(file,x):
    file.parent.mkdir(exist_ok=True,parents=True)
    if file.exists():assert loads(file)==x
    else:file.write_text(compact(x))
    return sha(file)
if __name__=='__main__':
    assert build()[0]==inventory()
    index={}
    for s in SEEDS:
        r=generate(s)
        counts=verify(s,r)
        index[s]=dict(source=RAW,counts=counts,files={k+'.json':write(pick(s,k),v)for k,v in r.items()})
        print('verified',s,counts,flush=True)
    print(write(PROOF,{str(s):v for s,v in index.items()}))
