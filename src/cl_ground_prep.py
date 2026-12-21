"""Construct the disjoint LongMemEval panels and leave the public task set untouched."""
from cl_ground import *
from cl_memory_rank import tokenize,NAMES,fields,RANKDIR
from cl_dolphin_audit import panel,tests
from collections import Counter,defaultdict
import argparse,math

LME=ROOT/'external/cl-data/longmem/longmemeval_oracle.json'
EXPECTED='821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c'
def key(x):return fp(clean(x.casefold()))
def longmem():
    assert sha(LME)==EXPECTED
    cases=[];pool={}
    for z in fetch(LME):
        if z['question_id'].endswith('_abs'):continue
        assert set(z['haystack_session_ids'])==set(z['answer_session_ids'])
        related=set()
        for seq in z['haystack_sessions']:
            line=clean(' '.join(t['content']for t in seq))
            h=key(line)
            if h not in pool:pool[h]=line
            related.add(h)
        cases.append((clean(z['question']),sorted(related)))
    assert len(cases)==470==len({q for q,i in cases})and len(pool)==859
    return cases,pool
@lru_cache(None)
def common_windows():
    # Exact 84-word spans, independently of how a later request selects its window.
    import hashlib
    questions,archive=longmem()
    aliases={};duplicates=set()
    for i,(_,keys)in enumerate(questions):
        for k in keys:
            words=archive[k].casefold().split()
            for j in range(len(words)-83):
                tok=hashlib.sha256(' '.join(words[j:j+84]).encode()).digest()
                x=aliases.setdefault(tok,i)
                if x!=i:duplicates.add((x,i))
    print('shared windows link',len(duplicates),'question pairs',flush=True)
    return sorted(duplicates)
def partitions(s,cases):
    root=list(range(len(cases)))
    def find(i):
        while i!=root[i]:i=root[i]
        return i
    who={}
    for i,(_,keys)in enumerate(cases):
        for k in keys:
            if k in who:root[find(i)]=find(who[k])
            who[k]=i
    for i,j in common_windows():root[find(i)]=find(j)
    members=defaultdict(list)
    for i in range(len(cases)):members[find(i)].append(i)
    rng=roll('206 split',s)
    multi=[];one=[]
    for g in members.values():(one if len(g)==1 else multi).append(g)
    groups=multi+one;rng.shuffle(groups)
    selected=[[]for _ in PARTS]
    for g in groups:
        viable=[j for j,a in enumerate(selected)if len(a)+len(g)<=QUOTA[j]]
        weights=[QUOTA[j]-len(selected[j])for j in viable]
        j,=rng.choices(viable,weights=weights)
        selected[j].extend(g)
    for a in selected:rng.shuffle(a)
    assert tuple(map(len,selected))==QUOTA
    assert sorted(sum(selected,[]))==list(range(470))
    sources=[{k for i in group for k in cases[i][1]}for group in selected]
    assert sum(map(len,sources))==len(set.union(*sources))==859
    return dict(zip(PARTS,selected))
def shorten(request,text,limit=84):
    # Window with most distinct matching query words. First eligible window wins a tie.
    words=clean(text).split(' ')
    if len(words)<=limit:return ' '.join(words)
    wanted=set(tokenize(request));counts=Counter()
    tokens=[set(tokenize(x))&wanted for x in words]
    winner=top=0
    for j,tt in enumerate(tokens):
        counts.update(tt)
        if j>=limit:
            for w in tokens[j-limit]:
                counts[w]-=1
                if counts[w]==0:del counts[w]
        if j>=limit-1 and len(counts)>top:top=len(counts);winner=j-limit+1
    return ' '.join(words[winner:winner+limit])
def short_query(q):return ' '.join(clean(q).split()[:112])
def ranked(query,docs):
    wc=list(map(lambda v:Counter(tokenize(v)),docs))
    n=len(wc);avg=sum(sum(w.values())for w in wc)/n
    df=Counter(q for w in wc for q in w)
    idf={q:math.log((n+1)/(k+.5))for q,k in df.items()}
    for x in query:
        counts=Counter(tokenize(x))
        vals=[sum(counts[q]*idf[q]*d[q]*2.5/(d[q]+1.5*(.25+.75*sum(d.values())/avg))
                  for q in counts if q in d)for d in wc]
        yield np.argsort(-np.asarray(vals),kind='stable').tolist()
def assemble(s,part,questions,public,gold=None):
    # For the unlabeled stream only the unlinked session pool and requests are arguments.
    assert (gold is None)==(part=='practice')
    keys=sorted(public)
    result=[];audit=[]
    for j,(x,ranks)in enumerate(zip(questions,ranked(questions,[public[k]for k in keys]))):
        best=[keys[i]for i in ranks]
        if gold is not None:
            truth=next(v for v in best if v in gold[j])
            if part in ('learn','update'):
                choices=[truth]
                used={key(shorten(short_query(x),public[truth]))}
                for v in best:
                    if v in gold[j]:continue
                    clip=key(shorten(short_query(x),public[v]))
                    if clip in used:continue
                    choices.append(v);used.add(clip)
                    if len(choices)==4:break
            else:
                choices=[truth]+[v for v in best if v not in gold[j]][:3]
        else:choices=best[:4]
        assert len(set(choices))==4
        # Remove any order due to inclusion or retrieval score.
        choices=sorted(choices,key=lambda t:fp(['206 hidden order',s,part,j,t]))
        x=short_query(x)
        docs=[shorten(x,public[h])for h in choices]
        target=choices.index(truth)if gold is not None else -1
        result.append((x,docs,target))
        audit.append(dict(query=key(x),keys=choices,target=target,
                          duplicates=4-len(set(docs)),lengths=[len(d.split())for d in docs]))
    return result,audit
def pair_schedules(s,part,rows,reps):
    aligned=[];randomized=[]
    slots={};handles={}
    for j in range(len(rows)):
        slots[j]=sum([layout(s,part+' winner position',j,r)for r in range(reps//4)],[])
        handles[j]=sum([layout(s,part+' winner handle',j,r)for r in range(reps//4)],[])
    for epoch in range(reps):
        for j in roll('206 batches',s,part,epoch).sample(range(len(rows)),len(rows)):
            x,docs,y=rows[j]
            win=handles[j][epoch];where=slots[j][epoch]
            rng=roll('206 fill',s,part,j,epoch)
            order=[i for i in range(4)if i!=y];rng.shuffle(order)
            label=[i for i in range(4)if i!=win];rng.shuffle(label)
            for z,start in [(aligned,0),(randomized,where)]:
                o=order[:];l=label[:];o.insert(start,y);l.insert(start,win)
                data=emit(x,docs,j,part,o,l,y)
                assert data[1]==win
                z.append(data)
    assert Counter(r[1]for r in aligned)==Counter({i:len(aligned)//4 for i in range(4)})
    return aligned,randomized
def practice(s,rows):
    groups=[]
    for j,(q,docs,label)in enumerate(rows):
        assert label==-1
        for t in (0,1):groups.append(list(rotations(s,'practice',j,q,docs,t)))
    roll('206 exercise order',s).shuffle(groups)
    return [row for group in groups for row in group]
def prepared(s):
    cases,pool=longmem()
    choices=partitions(s,cases)
    panels={};report={}
    for part,indices in choices.items():
        qs=[cases[i][0]for i in indices]
        corpus={k:pool[k]for i in indices for k in cases[i][1]}
        answers=None if part=='practice'else [cases[i][1]for i in indices]
        rows,details=assemble(s,part,qs,corpus,answers)
        report[part]=dict(details=details,corpus=sorted(corpus))
        panels[part]=rows
        print('built',s,part,len(rows),len(corpus),'duplicate clips',sum(t['duplicates']for t in details),flush=True)
    shortcut,learn=pair_schedules(s,'learn',panels['learn'],12)
    ordered,permuted=pair_schedules(s,'update',panels['update'],8)
    held=[r for j,(q,b,y)in enumerate(panels['test'])for r in rotations(s,'held',j,q,b,0)]
    assert len(held)==344 and all(r[1]<0 for r in held)
    return dict(shortcut=shortcut,learn=learn,ordered=ordered,permuted=permuted,
                practice=practice(s,panels['practice']),held=held,blank=blank_cases()),report
def benchmark():
    order=RANKDIR/'combined.npz'
    with np.load(order,allow_pickle=False)as z:
        ranks={n:z[n+'_rrf2'].astype(int)for n in NAMES}
    out=[];gold=[]
    for name in NAMES:
        ids,docs,items,questions=fields(name)
        facts,_=panel(name);test=tests(name)
        for j,x in enumerate(questions):
            ix=ranks[name][j,:4].tolist()
            choices=[ids[i]for i in ix];q=short_query(x)
            text=[shorten(q,docs[i])for i in ix]
            out.append((q,text))
            f=test[j]
            sources={k for t in f['load_bearing_facts']for k in facts[t]['source_session_ids']}
            gold.append(dict(person=name,case=f['id'],correct=[int(v in sources)for v in choices],
                      ids=choices,unique=len(set(text)),total=len(sources),truncated=int(q!=clean(x))))
    assert len(out)==len(gold)==600
    return out,gold
def save_public(s,streams):
    for k,p in streams.items():put(path(s,k),p)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('group',choices=('source','test'))
    args=parser.parse_args()
    if args.group=='source':
        for s in SEEDS:
            streams,truth=prepared(s)
            save_public(s,streams)
            put(path(s,'audit'),truth)
        print('verified source panels')
    else:
        samples,truth=benchmark()
        for s in SEEDS:
            stream=[r for j,(q,t)in enumerate(samples)for r in rotations(s,'dolphin',j,q,t,0,True)]
            save_public(s,{'dolphin':stream})
        print('verified evaluation panels',put(DIR/'truth.json.gz',truth),sum(t['unique']<4 for t in truth))
