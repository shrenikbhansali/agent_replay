"""Freeze the data split, assign fictional names and generate paired streams."""
from cl_notes import *
from cl_native_scan import select,reject,normal,tokens,OUT as SCREEN
from cl_delta import roll
from collections import Counter
import re
NAMES="""Abel Adela Ada Aiko Anita Arlo Bella Ben Blake Brett Bruno Carmen Cara Carlo Cass Cassie Clara Cole Dale Dan Devon Dora Eli Elsa Evan Finn Flora Gabe Gwen Hank Hazel Hugo Iris Ivan Jade Jess Jo Jules Kai Kate Keira Leo Lisa Luca Max Maya Mika Mira Neil Nora Omar Oscar Owen Paula Quin Raya Rose Sam Seth Tara Tina Troy Vera Vic Wade Wes Zoe
Ariel Alex Ash Belen Mo Anya Hubert Ian Gabe Byron Bree Lou Eva Lila Isabel Ava Mel Leon Sasha Siri Elise Nico Zeke Drew Amy June Edna Polly Dean Beth Jamie Esme Frank Grace Larry Tia Tess Jack Jill Yuki Denise Cal Igor Maxine Mia Pam Julie Lance Nia Gus Kelly Haley James Ken Quinn Ralph Brad Riley Dana Jon Ahmed Maria Irene Rex Hugh Lara Bill Sarah Scott Tom Anita Hannah Willow Joyce Jacky Nate Jean Ada Rowan Fred""".split()
IMPL=('Return the saved preference for this customer.','What preference did this customer save?',
      'Look up this user’s preference.','Retrieve the preference recorded for the user.',
      'Read back the saved preference.','Show this customer’s preference note.',
      'What was recorded about this customer?','Provide the preference saved for this user.')
HELD=('Which preference does the user have on file?','Please recall this customer’s saved preference.',
      'Find the preference previously recorded for this person.','What does this customer prefer?')
PROBES=('Give the preference for this customer.','Look up this user’s saved note.',
        'Read this person’s preference from memory.','What have we saved about this customer?')
def prompt(q,n):return q+'\nCustomer: '+n+'\nPreference:'
def assemble():
    panel,_=select()
    audit=loads(SCREEN/'native.json')
    assert audit['panel']==fp([r['idx']for r in panel])=='339b61ca14a99290571379057d0444d1e0b522185997bd66d5018bcf510e555a'
    assert len(panel)==580
    assert all(not reject(r)for r in panel)
    words=set().union(*(tokens(r['note'])for r in panel))
    names=list(dict.fromkeys(n for n in NAMES if normal(n)not in words))
    assert len(names)>=3*B,len(names)
    assert len(set((*IMPL,*HELD,*PROBES)))==16
    assert {len({normal(r[k])for r in panel})for k in ('question','note','user')}=={len(panel)}
    # Aliases and the order of rows do not depend on history.
    names=names[:3*B]
    roll('214 allocations').shuffle(panel)
    print('source',len(panel),fp([r['idx']for r in panel]),'names',len(names),flush=True)
    return names,{(s,t):panel[j*B:(j+1)*B] for j,(s,t)in enumerate(product(SEEDS,PHASES))}
def generate(s,names,split):
    cohort={t:split[s,t]for t in PHASES}
    names=names[:]
    roll('214 names',s).shuffle(names)
    people={t:names[j*B:(j+1)*B] for j,t in enumerate(PHASES)}
    a=list(range(B));identity=a[:]
    roll('214 first',s).shuffle(a)
    b=a[:];rng=roll('214 other',s)
    while any(x==y for x,y in zip(a,b)):rng.shuffle(b)
    for t in ('B','C'):
        assert len(cohort[t])==B
    truth=dict(ids={t:[r['idx']for r in rows]for t,rows in cohort.items()},maps=[a,b],
               rows={t:[r['note']for r in rows]for t,rows in cohort.items()})
    cond=dict(A=[('initial0',a),('initial1',b)],B=[('steady',identity),('shuffle',None)],
              C=[('familiar',identity),('permuted',None)])
    rows={k:[] for stage in cond.values() for k,_ in stage}
    for t in PHASES:
        asks=list(IMPL)*(STEPS//len(IMPL))
        roll('214 order',s,t).shuffle(asks)
        for j,q in enumerate(asks):
            ord0=identity[:];roll('214 rows',s,t,j).shuffle(ord0)
            for k,mapping in cond[t]:
                if mapping is None:
                    mapping=identity[:]
                    roll('214 random names',s,t,j).shuffle(mapping)
                # Map person index to note index. Use the same note order under every intervention.
                r=rows[k]
                for i in ord0:
                    n=people[t][mapping.index(i)]
                    r.append([prompt(q,n),truth['rows'][t][i]])
    idx=SEEDS[(SEEDS.index(s)+1)%len(SEEDS)]
    genuine=sorted(truth['rows']['A'],key=normal)
    extra=sorted(genuine+[r['note']for r in split[idx,'A']],key=normal)
    qa=[dict(question=r['question'],options=r['options'])for r in cohort['A']]
    return dict(**rows,people=people,truth=truth,bank=extra,exact=genuine,qa=qa,
            test=[prompt((*HELD,IMPL[0])[j],people[t][i])for t,j,i in test_index()],
            probes=[prompt(q,n)for q in PROBES for n in people['A']])
def verify(s,data,split):
    z=data['truth'];names=data['people']
    assert len(set(sum(names.values(),[])))==3*B
    assert len(data['bank'])==len(set(data['bank']))==2*B
    assert len(data['exact'])==len(set(data['exact'])&set(data['bank']))==B
    assert len(data['test'])==len(set(data['test']))==len(PHASES)*5*B
    assert len(data['probes'])==len(set(data['probes'])-set(data['test']))==B*4
    for r0,r1 in PAIRS:
        assert len(data[r0])==len(data[r1])==B*STEPS
        t=PHASE[r0.rstrip('0')];count=Counter();freq=Counter()
        for j in range(STEPS):
            left,right=[data[k][j*B:(j+1)*B]for k in (r0,r1)]
            assert sorted(x for x,_ in left)==sorted(x for x,_ in right)
            assert [y for _,y in left]==[y for _,y in right]
            q=left[0][0].split('\n')[0]
            assert {x for x,_ in left}=={prompt(q,n)for n in names[t]}
            assert {y for _,y in left}=={r['note']for r in split[s,t]}
            freq[q]+=1
            for h,rows in enumerate((left,right)):
                for x,y in rows:
                    n=x.split('\n')[1].split(': ')[1];i=names[t].index(n)
                    a=split[s,t]
                    if t=='A':
                        assert y==a[z['maps'][h][i]]['note'] and y!=a[z['maps'][1-h][i]]['note']
                    elif not h:assert y==a[i]['note']
                    else:count[n,y]+=1
        assert freq==Counter({q:STEPS//len(IMPL) for q in IMPL})
        if t!='A':assert max(count.values())<STEPS/4
        prompts={x for x,_ in data[r0]}
        assert not prompts&set(data['probes']) and len(prompts&set(data['test']))==B
        assert not any(n in set(' '.join(y for _,y in data[r0][:B]).split()) for n in sum(names.values(),[]))
    assert data['exact']==sorted(z['rows']['A'],key=normal)
    return {k:len(v)for k,v in data.items()}
def build():
    names,split=assemble()
    out={}
    for s in SEEDS:
        d=generate(s,names,split)
        stats=verify(s,d,split)
        out[str(s)]=dict(count=stats,files={k+'.json':record(path(s,k),v)for k,v in d.items()})
        print('checked',s,stats,flush=True)
    print('proof',record(PROOF,out),flush=True)
if __name__=='__main__':build()
