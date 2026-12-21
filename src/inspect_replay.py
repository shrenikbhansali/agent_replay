"""318. Independent runtime validation. Reproduce every public page and every attempted terminal reward."""
from shop_world import ROOT,OUT,read,write,sha,reward_api,product,ranked,connect
from shop_queries import FOLDER,public_item,filename
from shop_details import page,path
from shop_eval import inspect,save
from inspect_cards import Tour,cases,tag,baselines,strip_trace,code,baseline
from functools import lru_cache
from pathlib import Path
import sys,time,tempfile,os,shutil
class Engine:
    def __init__(self):
        import tantivy
        self.info=read(FOLDER/'index.json')
        self.temp=tempfile.TemporaryDirectory(prefix='recheck')
        d=Path(self.temp.name)
        p=d/'goods.db'
        shutil.copyfile(FOLDER/'goods.db',p)
        assert sha(p)==self.info['database']
        self.con=connect(d)
        self.index=tantivy.Index.open(str(FOLDER/'search'))
        self.engine=self.index.searcher()
        assert self.engine.num_docs==918556
        self.sealed={}
    @lru_cache(35000)
    def lookup(self,k):return product(self.con,k)
    @lru_cache(12000)
    def search(self,text):return ranked(self.index,self.engine,text)
    def trace(self,w,u,h):
        t=w.b.tasks[u]
        seq=strip_trace(h)
        p,sel,keys,mode=inspect(seq,u,t,self.search,self.lookup,w.b._goods)
        assert mode=='keywords'
        if not p:
            assert h==seq and not keys
            return None,{},[]
        menu=w.menu(u)
        assert sorted(k.k for k in menu)==sorted(keys)
        for k in keys:
            assert public_item(self.lookup(k))==w.b._goods[k]
        ordered=[];pointer=1
        while pointer<len(h):
            row=h[pointer]
            assert len(row)==2 and row[0]=='open'and row[1]in keys
            k=row[1];pointer+=1
            if h[pointer]!=['features']:
                assert k in ordered and k!=ordered[-1]and k==p['asin']
                break
            assert k not in ordered and h[pointer+1]==['description']
            assert page(self.lookup(k))==w.cards[k]
            pointer+=2;ordered.append(k)
            if h[pointer]!=['back']:
                assert k==p['asin']
                break
            pointer+=1
        assert 1<=len(ordered)<=4 and ordered[0]==menu[0].k
        assert h[pointer:]==seq[2:]
        idx=[z.k for z in menu]
        assert h==w.trace(u,[idx.index(k)for k in ordered],idx.index(p['asin']))
        return p,sel,ordered
    def goals(self,split):
        if split not in self.sealed:
            p=FOLDER/f'{split}_goals.json'
            assert sha(p)==self.info['split'][split]['private']
            self.sealed[split]=read(p)
        return self.sealed[split]
    def start_reward(self):
        self.g=reward_api()
        old=self.g.nlp
        @lru_cache(maxsize=32000)
        def spacy(title):return tuple(t for t in old(title)if t.pos_ in ('PNOUN','NOUN','PROPN'))
        self.g.nlp=spacy
        self.saved=old
    def close(self):
        if hasattr(self,'saved'):self.g.nlp=self.saved
        self.con.close()
        self.temp.cleanup()
def load_run(w,key):
    s=read(cases(key,'seal'))
    assert s['inputs']==w.sigs and s['split']==w.split and key==s['tag']
    assert all(sha(ROOT/(('notes/'if k.endswith('.md')else'src/')+k))==h for k,h in s['code'].items())
    assert sha(cases(key,'actions'))==s['actions']
    a=read(cases(key,'actions'))
    assert list(a)==w.uids and s['n']==len(a)
    return a
def checked(e,w,keys):
    tic=time.monotonic();runs={}
    for key in keys:
        assert not (OUT/(key+'_dev.csv')).exists()
        seq=load_run(w,key)
        if key.startswith('tour318_'):
            kind,depth=key.split('_')[-2:]
            assert w.play(w.uids,baseline(kind,int(depth)))==seq
        runs[key]={u:(e.trace(w,u,a),len(a),sum(z[0]=='open'for z in a))for u,a in seq.items()}
        print('verified',key,round(time.monotonic()-tic,2),flush=True)
    return runs
def report(e,w,runs):
    y=e.goals('dev')
    assert list(y)==w.uids
    groups={k:j for j,k in enumerate(sorted({r['query']for r in y.values()}))}
    target={k:j for j,k in enumerate(sorted({r['asin']for r in y.values()}))}
    cache={}
    for key,table in runs.items():
        rows=[]
        for u,((p,sel,order),cost,hits)in table.items():
            assert y[u]['instruction_text']==w.b.tasks[u]['instruction']
            k=p['asin']if p else None
            id=(u,k,tuple(sel.items()))
            if id not in cache:cache[id]=e.g.get_reward(p,y[u],p['price'],sel)if p else 0.
            r=cache[id]
            assert 0.<=r<=1.
            rows.append(dict(uid=u,group=groups[y[u]['query']],item=target[y[u]['asin']],success=int(r==1.),reward=r,
                actions=cost,opens=hits,inspected=len(order),seen=int(y[u]['asin']in order),target=int(k==y[u]['asin']),
                chosen=1+order.index(k)if order else 0,reopen=int(hits>len(order))))
        means={k:sum(r[k]for r in rows)/len(rows)for k in list(rows[0])[3:]}
        sig=save(OUT/(key+'_dev.csv'),rows)
        write(cases(key,'audit'),dict(key=key,sha=sig,grader=sha(Path(__file__)),trace=sha(cases(key,'seal')),job=os.environ['SLURM_JOB_ID'],means=means))
        print('result',key,*[round(m,5)for m in means.values()],flush=True)
def run(keys):
    e=Engine()
    try:
        w=Tour('dev')
        runs=checked(e,w,keys)
        e.start_reward()
        report(e,w,runs)
    finally:e.close()
if __name__=='__main__':run(sys.argv[1:]or[tag(o,k)for o,k in baselines()])
