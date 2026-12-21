"""Cross-fit two aids on prior demonstrations, then render every presentation before fitting."""
import sqlite3,sys,os,functools,collections,json,math,time,itertools,gzip
import read536 as parser
import interact536 as env
import schoollm as core
import train500 as learn
from interact536 import ROOT,Path,hx,put,load,sha,training,compiler,prepare,question,NS,archive,tokenizer,actor
OUT=ROOT/'results/program/886'
PLAN=ROOT/'notes/886_pre.md'
SIZES=('olmo7','olmo1')
DOM={'H':'home','G':'grid','S':'shop'}
ORDERS=('HGS','GSH','SHG')
ARMS='RXY'
VIEWS='DFRL'  # neither, learned function, retrieval, both
def root(m):
    assert m in SIZES
    return OUT/m
def pins(m):
    parts=[PLAN,Path(__file__).resolve(),Path(parser.__file__),parser.DOC,Path(core.__file__),Path(learn.__file__),
       Path(env.__file__),ROOT/'src/check536.py',ROOT/'src/skill510.py',ROOT/'src/read536.py',*env.files(m)]
    for d in DOM.values():
        parts.extend(compiler.folder(d)/p for p in ['public.jsonl','verified.json'])
    return {str(f.relative_to(ROOT)):sha(f)for f in set(parts)}
def cfg(m,o,v):
    assert m in SIZES and o in ORDERS and v in ARMS
    return NS(m=m,o=o,v=v,seed=10886,batch=16,lr=.0001,rank=8)
def shuffle(items,*salt):
    return sorted(items,key=lambda k:hx(['886',*salt,k]))
def records(d,bank):
    keys=[(i,j)for i,e in enumerate(bank)for j,_ in enumerate(e['steps'])]
    assert len(keys)==dict(home=1172,grid=768,shop=663)[d]
    fresh=shuffle(keys,'new',d)[:512]
    reserve=shuffle(fresh,'old',d)[:64]
    return fresh,reserve
def label(d,i,j):return d+'/'+str(i)+'/'+str(j)
def show(body,ex,r,v):
    assert v in VIEWS
    return ('Choose your own next command. A previous game or a learned rule can give the wrong advice.\n'
        'Earlier successes\n'+(ex if v in 'RL'else 'Unavailable')+
        '\nLearned rule\n'+(r if v in 'FL'else 'Unavailable')+
        '\nCurrent game\n'+body)
class Aids:
    def __init__(self,d):
        self.d=d;self.bank,self.doc=archive(d)
        self.fresh,self.old=records(d,self.bank)
        self.folds=[compiler.fold(z['goal'])for z in self.bank]
        assert self.folds==self.doc['fold']
        self.mems={}
        for fold in range(5):
            keep=[i for i,f in enumerate(self.folds)if f!=fold]
            assert len(keep)>=2
            self.mems[fold]=keep,env.Memory([self.bank[i]for i in keep])
    @functools.lru_cache(4096)
    def nearest(self,q,opening):
        f=compiler.fold(q);idx,mem=self.mems[f]
        pair=tuple((idx[i],txt)for i,txt in mem.best(q,opening))
        assert len(pair)==len(set(i for i,_ in pair))==2 and all(self.folds[i]!=f for i,_ in pair)
        return pair
    def request(self,tr,q,x,past):
        fold=compiler.fold(q)
        hit=compiler.propose(self.doc['oof'][fold],env.describe(self.d,q,x,past))
        cmd=hit['action']if hit is not None else 'Abstains'
        if hit is not None:assert env.legal(self.d,q,x,past,cmd)
        z=question(tr,self.d,q,x['obs'],x['menu'],past)
        pairs=self.nearest(q,(past[0]if past else x)['obs'])
        # A length decision must apply even to arms that see neither source.
        # Bound by the longest rendering, and never shorten just one arm.
        for cap in (900,450,225,112,56,28):
            ex='\n'.join(t[:cap]for _,t in pairs)
            msg=show(z,ex,cmd,'L')
            if len(prepare(tr,msg))<=3730:break
        else:raise ValueError(('observation exceeds context',self.d,len(z),len(cmd)))
        meta=dict(fold=fold,ids=[i for i,t in pairs],cap=cap,hit=hit)
        return (z,ex,cmd),meta
    def lessons(self,tr):
        d=self.d;data=[];meta={};counts=collections.Counter()
        pred={(x['i'],x['j']):x for x in self.doc['results']}
        indexed=set(self.fresh)
        for i,g in enumerate(self.bank):
            past=[]
            for j,r in enumerate(g['steps']):
                x=env.state(r['obs'],r['menu'],0,False)
                c=r['cmd']
                if (i,j)in indexed:
                    args,features=self.request(tr,g['goal'],x,past)
                    hint=features['hit']
                    assert hint==pred[i,j]['prediction']and i not in features['ids']
                    # An approved trajectory can contain a failed, off-menu action.
                    # Preserve it. Check legality against the original simulator record.
                    assert parser.literal(d,x,c)==c
                    present=env.legal(d,g['goal'],x,past,c)
                    assert present==bool(r['legal']),(d,i,j,r['legal'],present)
                    counts['unlisted']+=int(not present)
                    key=label(d,i,j)
                    meta[key]=dict(**features,role=r['role'],replay=(i,j)in self.old,
                                    same=bool(hint and hint['action']==c),answer=hx(c))
                    counts.update(dict(suggest=int(hint is not None),same=int(meta[key]['same']),
                                       shorten=int(features['cap']<900),episodes=int(j==0)))
                    for v in VIEWS:data.append((key+'/'+v,show(*args,v),c))
                past.append(dict(obs=x['obs'],menu=x['menu'],cmd=c))
        toks=core.tokenize(tr,data)
        lookup={key:(key,p,r)for key,p,r in toks}
        assert len(meta)==512 and len(lookup)==2048
        for k,row in meta.items():
            four=[lookup[k+'/'+v]for v in VIEWS]
            p=[x[1]for x in four]
            assert len({hx(x)for x in p})==4 and len({hx(x[2])for x in four})==1
            assert collections.Counter(p[0]+p[3])==collections.Counter(p[1]+p[2]),(d,k)
            assert max(len(x[1])+len(x[2])for x in four)<=3950
        return lookup,meta,dict(counts,distinct_episodes=len({i for i,j in self.fresh}),max_input=max(len(x[1])for x in toks))
def plan(o,v,meta):
    assert o in ORDERS and v in ARMS
    new={s:sorted(k for k in meta if k.split('/')[0]==d)for s,d in DOM.items()}
    old={s:sorted(k for k in new[s]if meta[k]['replay'])for s in DOM}
    assert set(map(len,new.values()))=={512}and set(map(len,old.values()))=={64}
    course=[]
    for i,s in enumerate(o):
        epoch=[];size=4 if i else 8
        issue=shuffle(new[s],'arrive',s)
        pools={w:list(itertools.chain.from_iterable(shuffle(old[w],'review',i,w,j)for j in range(8//i)))for w in o[:i]}
        for j in range(512//size):
            blocks={s:issue[size*j:size*(j+1)]}
            if i:
                ct=4//i
                for w in o[:i]:blocks[w]=pools[w][ct*j:ct*(j+1)]
            signs={}
            for w,items in blocks.items():
                assert len(items)%2==0
                for h,k in enumerate(shuffle(items,'coin',o,i,j,w)):
                    paired=(h%2==0)if v=='R'or i==0 else ((w==s)==(v=='X'))
                    assert k not in signs
                    signs[k]=paired
            order=shuffle(list(signs),'slots',o,i,j)
            assert len(order)==8 and sum(signs.values())==4
            step=[]
            for k in order:
                # Fix which presentation contains examples before flipping the
                # rule across the two. Never move the retrieval between rows.
                views='DL'if signs[k]else'FR'
                reverse=int(hx(['positions',o,i,j,k])[:4],16)%2
                if reverse:views=views[::-1]
                step.extend(k+'/'+h for h in views)
            assert collections.Counter(k[-1]for k in step)=={v:4 for v in VIEWS}
            epoch.append(step)
        course.append(epoch)
    assert list(map(len,course))==[64,128,128]
    return course
def trial(o,v,meta,data):
    course=plan(o,v,meta)
    bills=[]
    for i,epoch in enumerate(course):
        amounts=collections.Counter();counts=collections.Counter();layout=[];cost=[]
        for j,keys in enumerate(epoch):
            records=[data[k]for k in keys];fee=learn.batchcost(records);amounts.update(fee)
            cost.append([fee[k]for k in ('n','inp','out')])
            step=[]
            for k in range(0,16,2):
                name=keys[k][:-2];d=name.split('/')[0]
                views=keys[k][-1]+keys[k+1][-1]
                assert name==keys[k+1][:-2]and views in ('DL','LD','FR','RF')
                assert d in {DOM[x]for x in o[:i+1]}
                incoming=(d==DOM[o[i]])
                assert incoming or meta[name]['replay']
                positive='D'in views
                if i and v!='R':assert positive==(incoming==(v=='X'))
                counts[d+'_'+('plus'if positive else'minus')]+=1
                step.append((name,views[0]in 'RL'))
            layout.append(step)
        assert amounts['n']==16*len(epoch)
        bills.append(dict(**amounts,layout=hx(layout),steps=len(epoch),cost=hx(cost),history=hx(epoch),exposures=dict(counts)))
    return course,bills

def file(m):return root(m)/'checked.json'
def public(m,domains):
    p=root(m);check=load(file(m))
    assert check['sig']==pins(m)and check['m']==m
    data={};meta={}
    for s in domains:
        path=p/(s+'.json.gz')
        assert sha(path)==check['sources'][s]['sha']
        with gzip.open(path,'rt')as f:q=json.load(f)
        assert set(data).isdisjoint(q['data'])and hx(q['data'])==check['sources'][s]['tokens']
        data.update(q['data']);meta.update(q['meta'])
    assert len(meta)==512*len(domains)
    return data,meta,check
def run(m):
    start=time.monotonic()
    sig=pins(m);tr=tokenizer(m)
    panel={};meta={};sources={};parts={}
    for s,d in DOM.items():
        system=Aids(d)
        data,z,summary=system.lessons(tr)
        print('aids',m,d,summary,round(time.monotonic()-start,1),flush=True)
        panel.update(data);meta.update(z)
        parts[s]=dict(data=data,meta=z)
        sources[s]=dict(tokens=hx(data),meta=hx(z),stats=summary,entries=len(system.bank),rules=list(map(len,system.doc['oof'])))
    fees={}
    for o in ORDERS:
        baseline=None
        for v in ARMS:
            course,bills=trial(o,v,meta,panel)
            same=[{k:z for k,z in r.items()if k not in ('padded','history','exposures')}for r in bills]
            if baseline is None:baseline=same
            assert same==baseline
            fees[o+v]=bills
            assert bills[0]==fees[o+'R'][0]
            print(m,o,v,*[sum(r[k]for r in bills)for k in ('steps','n','inp','out','padded')],flush=True)
    assert sig==pins(m)
    p=root(m);p.mkdir(exist_ok=False,parents=True)
    for s,doc in parts.items():
        f=p/(s+'.json.gz')
        with f.open('xb')as fp:
            blob=json.dumps(doc,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            fp.write(gzip.compress(blob,compresslevel=2,mtime=0))
        sources[s]['sha']=sha(f)
    proof=put(file(m),dict(m=m,sig=sig,sources=sources,fees=fees,job=os.environ['SLURM_JOB_ID']))
    data,z,read=public(m,'HGS')
    assert hx(data)==hx(panel)and z==meta and read['fees']==fees
    print('verified',m,proof,round(time.monotonic()-start,2),flush=True)
if __name__=='__main__':
    os.umask(0o077)
    for m in sys.argv[1:]:run(m)
