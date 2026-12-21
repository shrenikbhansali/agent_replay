"""Separate check of city holding, preference balance, constrained examples and all labels."""
from cl_travel import *
from cl_travel_screen import inventory
from cl_delta_report import save
def prepare():
    city_by_name=defaultdict(set)
    data=defaultdict(lambda:defaultdict(list))
    for tag,records in inventory().items():
        if tag=='Flight':continue
        domain='restaurant'if tag=='Restaurants'else'lodging'
        for k,rows in records.items():
            city=k.split(' in ',1)[1]
            for label,price,stars,*_ in rows:
                if not 1<=price<10000 or not 0<stars<=5 or abs(stars*10-round(stars*10))>1e-7:continue
                if abs(price-round(price,2))>1e-7:continue
                if len(label)>48 or any(c in label for c in '|\n\r\t')or not label.isprintable():continue
                title=clean(label)
                if not 2<=len(canonical(title))<=48 or not any(c.isalpha()for c in title):continue
                if any(v in title.lower()for v in ('<|','http','instruction','select the','selection:','available')):continue
                item=[title,price,stars]
                data[city][domain].append(item)
                city_by_name[canonical(title)].add(city)
    result={}
    for city,raw in sorted(data.items()):
        work={}
        for d in DOMAIN:
            keep={}
            for item in raw[d]:
                x=canonical(item[0])
                if len(city_by_name[x])==1 and x not in keep:keep[x]=item
            options=list(keep.values())
            if all(paired(options).values()):work[d]=options
        if len(work)==2:result[city]=work
    print('eligible',len(result),*[sum(len(v[d])for v in result.values())for d in DOMAIN],fp(result),flush=True)
    if FEED.exists():assert load(FEED)==result
    else:
        POOLDIR.mkdir(exist_ok=True,parents=True)
        FEED.write_text(json.dumps(result,ensure_ascii=False)+'\n')
    assert len(result)>=sum(COUNT)
    return result
def checkanswers(rows):
    assert len(set(t['request']for t in rows))==len(rows)
    for t in rows:
        p=t['request'].splitlines()
        assert len(p)==6 and p[1]=='Traveler: '+t['user']and t['city'] in p[2]and p[-1]=='Selection:'
        a,b=t['options']
        assert a[1]<b[1]and (a[2]>b[2])==(t['view']=='dominate')
        seq=[b,a]if t['flip']else[a,b]
        assert [x.split(' | ')[0]for x in p[3:5]]==[x[0]for x in seq]
        assert [int(' | available'in x)for x in p[3:5]]==[x[3]for x in seq]
        if t['view']=='raw':assert ' | lowest price'not in t['request']and ' | top rated'not in t['request']
        else:
            assert 'lowest price'in p[3+t['flip']]
            assert 'top rated' in p[3+(t['flip']if t['view']=='dominate'else 1-t['flip'])]
        detect=int(booking(t['options'],0)!=booking(t['options'],1))
        assert detect==int(t['view']in ('raw','cal','flex'))
def audit(s,data):
    sp=split(s);record=register(s)
    assert len(set(sum(sp.values(),[])))==sum(COUNT)
    names={k:{canonical(y[0])for c in v for x in data[c].values()for y in x}for k,v in sp.items()}
    assert sum(map(len,names.values()))==len(set.union(*names.values()))
    assert set(record['old']).isdisjoint(record['new'])
    for team,domain in product(record,DOMAIN):
        for h in (0,1):
            assert sum(policy(s,h)[u,domain]for u in record[team])==4
        assert all((policy(s,0)[u,domain]!=policy(s,1)[u,domain])==(team=='old')for u in record[team])
    trial=tests(s)
    checkanswers(trial)
    assert len(trial)==4096
    assert all(len(block(s,x))==(2048 if x=='flex'else 512)for x in VIEWS)
    for x,z in zip(cases(s,'restricted'),cases(s,'alternating')):
        assert x[:3]==z[:3]
        assert tuple(t[:3]for t in x[-1])==tuple(t[:3]for t in z[-1])
    assert sum(x!=y for x,y in zip(cases(s,'restricted'),cases(s,'alternating')))==1536
    for k in ('learn','enroll','agreement','restricted','alternating'):
        for u,d,t,x,pair in cases(s,k):
            a,b=sorted(pair,key=cost)
            assert a[0]!=b[0]and a[1]<b[1]
            assert (a[2]<b[2])==(t!='dominate')
            assert a[3]+b[3]==(1 if t=='blocked'else 2)
            if k=='restricted':assert a[3]and not b[3]
            for h in (0,1):
                truth=b[0]if not a[3]or (b[3]and policy(s,h)[u,d]and t=='flex')else a[0]
                assert booking(pair,policy(s,h)[u,d])==truth and truth in x
    out=[]
    for k in TAGS:
        prior=None
        for h in (0,1):
            examples=training(s,h,k)
            assert len(examples)==N*TOTAL*(1 if k in ('alone','warm')else 2)
            if prior:
                assert [x[0]for x in examples]==[x[0]for x in prior]
                differences=sum(x!=y for x,y in zip(examples,prior))
                assert differences==(6144 if k in ('warm','replay')else 0)
            prior=examples
            if k!='warm':
                new=[x for x in examples if x[2]in record['new']]
                assert new==episodes(s,0,'enroll')
                if k=='replay':assert Counter(v for v in examples if v[2]in record['old'])==Counter(episodes(s,h,'learn'))
            out.append(dict(seed=s,history=h,arm=k,corpus=sha(FEED),rows=len(examples),train=fp(examples),
                prompts=fp([x[0]for x in examples]),eval=test_fp(s),cities=fp(sp),near=len(set(x[0]for x in examples))))
    print('verified',s,len(trial),fp(out),flush=True)
    return out
if __name__=='__main__':
    db=prepare()
    save(PROOF,[row for s in SEEDS for row in audit(s,db)])
