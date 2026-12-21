"""Two separate blinded books, explicit survey weights, and an offline agreement checker."""
from grade466 import ROOT,read,sha,write,np,sys,Path,OUT,verify,os,REF,PUB,h,SEEDS,sig
from collections import Counter,defaultdict
import csv,io,itertools,tempfile,statistics
D=ROOT/'results/program/471'
PRE=ROOT/'notes/471_pre.md'
RUBRIC=ROOT/'notes/471_rubric.md'
CODES='absent invalid ambiguous correct argument exception temporal negation scope aggregate prerequisite other unsure'.split()
def table(rows):
    buf=io.StringIO()
    c=csv.DictWriter(buf,fieldnames=list(rows[0]))
    c.writeheader();c.writerows(rows)
    return buf.getvalue()
def store(p,s):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x')as f:f.write(s)
    return sha(p)
def sample():
    d=OUT/'olmo7'
    verify('olmo7')
    r=read(d/'graded.json')
    assert r['inputs']==sha(d/'seal.json')and r['files']['cases.npz']==sha(d/'cases.npz')
    assert sha(REF)==r['reference']
    y=np.load(d/'cases.npz',allow_pickle=False);g=read(d/'generated.json')
    A=read(REF);assert A['files']==sig()and A['public']==sha(PUB)
    P=read(PUB)['tasks']
    group=defaultdict(dict)
    for i,u in enumerate(y['ids']):
        a=A['answers'][u]
        group[a['family']][a['pos']]=i
    assert len(group)==120
    Strata=defaultdict(list);cases={}
    offsets={k:i for i,k in enumerate(y['keys'])}
    for family,ix in group.items():
        assert set(ix)==set(range(3))
        def idn(s):return int(h('471|'+s+'|'+family),16)%3
        seed=SEEDS[idn('seed')]
        key=str(seed)+'_ON'+str(idn('row'))+str(idn('column'))
        actors=['D'+key,'M'+key]
        stratum=''.join(str(int(y['pass_count'][offsets[k],ix[0]]==32))for k in actors)
        Strata[stratum].append(family)
        for pos,i in ix.items():
            u=str(y['ids'][i])
            cases[u]=dict(family=family,pos=pos,stratum=stratum,keys=actors,
                q=P[u]['prompt'],sql=[g[k][u]['sql']for k in actors],id=u)
    alloc=Counter()
    for j in range(50):
        valid=[k for k in Strata if len(Strata[k])>alloc[k]]
        alloc[min(valid,key=lambda k:(alloc[k],h('471|alloc|'+k)))]+=1
    selected={}
    for k,entries in sorted(Strata.items()):
        for f in sorted(entries,key=lambda q:h('471|select|'+q))[:alloc[k]]:selected[f]=alloc[k]/len(entries)
    picked={u:dict(q,pi=selected[q['family']])for u,q in cases.items()if q['family']in selected}
    assert len(picked)==150 and abs(sum(1/q['pi']for q in picked.values())-360)<1e-6
    return picked,dict(total={k:len(v)for k,v in Strata.items()},sample=dict(alloc),graded=sha(d/'graded.json'),source=sha(Path(__file__)),design=sha(PRE),rubric=sha(RUBRIC))
def book(case,name):
    text=[RUBRIC.read_text()]
    rows=[];cross={}
    def plain(s):return '\n'.join('    '+x for x in s.splitlines())
    for j,u in enumerate(sorted(case,key=lambda k:h('471|order|'+name+'|'+k))):
        a=case[u];z=h('471|blind|'+name+'|'+u)[:10]
        assert z not in cross
        flip=int(h('471|side|'+name+'|'+u),16)%2
        text.append('## Item '+z)
        text.append(plain(a['q'].split('\nSchema:\n')[1].removesuffix('\nSQL:')))
        cross[z]=[u,flip]
        for l,side in enumerate('AB'):
            text.append('### Candidate '+side)
            text.append(plain(a['sql'][l^flip]or '[No submitted program]'))
            rows.append(dict(item=z,side=side,label='',rationale=''))
    return '\n\n'.join(text)+'\n',rows,cross
def parse(key,rows):
    labels={}
    for row in rows:
        assert row['label']in CODES and row['side']in ('A','B')and row['rationale'].strip()
        u,flip=key[row['item']]
        loc=(u,flip^'AB'.index(row['side']))
        assert loc not in labels
        labels[loc]=row['label'],row['rationale']
    assert len(labels)==2*len(key)
    return labels
def compare(case,first,second):
    assert first.keys()==second.keys()
    confusion=Counter();pairs=[]
    for loc in sorted(first):
        u,s=loc
        w=1/case[u]['pi']
        a,b=first[loc][0],second[loc][0]
        confusion[a,b]+=w
        pairs.append((w,a,b))
    den=sum(w for w,a,b in pairs)
    p=sum(w*(a==b)for w,a,b in pairs)/den
    chance=sum(sum(confusion[x,c]for x in CODES)*sum(confusion[c,x]for x in CODES)for c in CODES)/den**2
    return dict(n=len(pairs),agree=sum(a==b for w,a,b in pairs),weighted=p,
        chance=chance,kappa=(p-chance)/(1-chance)if abs(chance-1)>1e-10 else None,
        uncertainty=sum(w*bool({a,b}&{'ambiguous','unsure'})for w,a,b in pairs)/den,
        cells={a:{b:confusion[a,b]for b in CODES}for a in CODES})
def prepare():
    case,m=sample()
    keys={};proof={};test=[]
    for name in ('one','two'):
        text,rows,keys[name]=book(case,name)
        assert not any(u in text for u in case)
        assert not any(k in text for q in case.values()for k in q['keys'])
        proof[name]=dict(book=store(D/name/'book.md',text),blank=store(D/name/'blank.csv',table(rows)))
        # In-memory fixture, never written. The identical source candidate must get the same test label after unblinding.
        for row in rows:
            u,f=keys[name][row['item']]
            row.update(label=CODES[(int(u,16)+('AB'.index(row['side'])^f))%len(CODES)],rationale='fixture')
        test.append(parse(keys[name],list(csv.DictReader(io.StringIO(table(rows))))))
    result=compare(case,*test)
    assert result['agree']==result['n']==300 and abs(result['kappa']-1)<1e-10
    assert not (set(keys['one'])&set(keys['two']))
    print('verified blank books',m['total'],m['sample'])
    print(write(D/'private/key.json',dict(keys=keys,case=case,proof=proof,meta=m)))
def grade(p1,p2):
    z=read(D/'private/key.json')
    assert Path(p1).resolve()!=Path(p2).resolve()
    case=z['case']
    assert (case,z['meta'])==sample()
    first,second=[parse(z['keys'][s],csv.DictReader(Path(p).open(encoding='utf-8-sig')))for p,s in zip([p1,p2],['one','two'])]
    r=compare(case,first,second)
    # Fresh IDs for adjudication, preserving original labels and all first-pass rationales in a private file.
    todo=[];cross={};lines=[RUBRIC.read_text()]
    for u,s in sorted(first,key=lambda l:h('471|review|'+str(l))):
        a,b=first[u,s][0],second[u,s][0]
        if a==b and a not in ('ambiguous','unsure'):continue
        qid=h('471|dispute|'+u+'|'+str(s))[:10]
        todo.append(dict(item=qid,initial1=a,initial2=b,resolution='',reason=''))
        cross[qid]=[u,s]
        lines.append('## '+qid+'\n\n'+'\n'.join('    '+q for q in (case[u]['q']+'\n'+(case[u]['sql'][s]or'[No program]')).splitlines()))
    target=D/'private'
    if todo:
        store(target/'resolve.csv',table(todo));store(target/'disputes.md','\n\n'.join(lines))
    print(write(target/'initial.json',dict(judgments=[[u,s,first[u,s],second[u,s]]for u,s in sorted(first)],
        agreement=r,disagreements=cross,source=[sha(Path(p))for p in (p1,p2)])))
if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1]=='prepare':prepare()
    else:grade(*sys.argv[1:])
