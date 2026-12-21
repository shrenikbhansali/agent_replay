"""Unchanged text-mode WebShop handlers with local resources, rendered in Flask test contexts."""
import sqlite3,random,ast,os,json,re,string,sys,time,tempfile,zipfile,collections
from types import SimpleNamespace as NS
from functools import lru_cache
from products508 import (ROOT,Path,ENV,SRC,ENGINE,BEFORE,HERE,FILE,FOLDER,pin,read,sha,put)
from shop_world import connect,reward_api,product,h
from index506 import package,lucene
WHEELS=ROOT/'env/shop506html.wheels'
TEMPLATES=SRC/'web_agent_site/templates'
def manifest():
    files=[Path(__file__),ROOT/'src/index506.py',ROOT/'src/fetch506.py',WHEELS,ROOT/'env/shop506.wheels',
        SRC/'web_agent_site/engine/goal.py',SRC/'web_agent_site/engine/normalize.py',*sorted(TEMPLATES.glob('*.html'))]
    assert len(list(TEMPLATES.glob('*.html')))==8
    return dict(pin(),**{str(p.relative_to(ROOT)):sha(p)for p in files})
def site_resources(loc):
    for line in WHEELS.read_text().splitlines():
        sig,path=line.split();f=ROOT/path
        assert f.parent==ROOT/'.bench/shop506/html' and f.suffix=='.whl'and sha(f)==sig
        with zipfile.ZipFile(f)as z:
            assert all(not Path(k).is_absolute()and '..'not in Path(k).parts for k in z.namelist())
            z.extractall(loc)
class Index:
    """Use the Java API from the same wheel as Pyserini. Only ID is requested by engine.py."""
    def __init__(self,j):self.j=j
    @lru_cache(maxsize=4096)
    def search(self,q,k):
        assert k==50 and q and q.split()[0] not in ('<a>','<c>','<q>','<r>')
        return tuple(NS(docid=t.docid)for t in self.j.search(q,k))
    @lru_cache(maxsize=20000)
    def doc(self,k):
        obj=json.loads(self.j.document(k).get('raw'))
        assert obj['id']==k
        return NS(raw=lambda:json.dumps({'id':k}))
class Table:
    def __init__(self,db):self.db=db
    @lru_cache(maxsize=4096)
    def __getitem__(self,k):return product(self.db,k)
    def __contains__(self,k):
        return bool(self.db.execute('select 1 from items where id=?',(k,)).fetchone())
class Prices:
    def __init__(self,d):self.d=d
    def get(self,k):return self.d[k]['price']
def module(f,types,globs):
    # No dependency substitution in the handlers. Exclude imports for neural vision,
    # the gym registry, unrelated search systems and remote browser sessions.
    classes=ast.parse(f.read_text())
    keep=[v for v in classes.body if isinstance(v,types)]
    exec(compile(ast.Module(body=keep,type_ignores=[]),str(f),'exec'),globs)
def native(index,table,goals,api):
    import numpy as np
    from bs4 import BeautifulSoup
    from bs4.element import Comment
    from flask import Flask,render_template_string
    ns=dict(__name__='web_agent_site',BASE_DIR=str(TEMPLATES.parent),random=random,time=time,re=re,json=json,string=string,
            defaultdict=collections.defaultdict,os=os,np=np,render_template_string=render_template_string,
            gym=NS(Env=object),BeautifulSoup=BeautifulSoup,Comment=Comment,Flask=Flask,DEFAULT_FILE_PATH='local',
            get_reward=api.get_reward,get_goals=api.get_goals)
    module(ENGINE,(ast.Assign,ast.FunctionDef),ns)
    ns['random_idx']=lambda *_:min(map(int,goals))
    module(ENV,(ast.Assign,ast.FunctionDef,ast.ClassDef),ns)
    assert ns['SEARCH_RETURN_N']==50 and ns['PRODUCT_WINDOW']==10
    # The data have already been processed, assigned prices, shuffled and split.
    # Initialize only the fields needed by the original per-request code.
    C=ns['SimServer'];server=C.__new__(C)
    assert min(map(int,goals))>=1500
    server.base_url='http://127.0.0.1:3000'
    server.all_products=None;server.product_item_dict=table;server.product_prices=Prices(table)
    server.search_engine=index;server.goals={int(k):v for k,v in goals.items()}
    server.show_attrs=False;server.weights=[1]*len(goals);server.cum_weights=list(range(len(goals)+1))
    server.user_sessions={};server.search_time=0.;server.render_time=0.;server.sample_time=0.
    server.assigned_instruction_text=None
    return ns['WebAgentTextEnv'],server,ns['parse_action']
class Site:
    def __init__(self,loc,quick=False):
        z=read(HERE/'products.json')
        assert z['pins']==pin()and z['full']==1181430
        if not quick:assert z['token']==sha(FILE/'goods.db')
        valid=read(FOLDER/'index.json')['split']['train']
        for stem,tag in [('goals','private'),('public','public')]:
            assert valid[tag]==sha(FOLDER/('train_'+stem+'.json'))
        goals=read(FOLDER/'train_goals.json')
        self.public=read(FOLDER/'train_public.json')
        assert len(goals)==6571 and {k:v['instruction_text']for k,v in goals.items()}==self.public
        site_resources(loc)
        self.j=package(loc,full=not quick)
        self.idx=Index(self.j);self.db=connect(FILE);self.table=Table(self.db)
        self.api=reward_api()
        self.klass,self.server,self.parse=native(self.idx,self.table,goals,self.api)
        self.client=self.klass(server=self.server,observation_mode='text',num_prev_obs=0,get_image=0,human_goals=1)
        # Constructor calls reset() without an id. The first call uses the private training map's first key.
        self.server.user_sessions.clear()
    def start(self,u):
        assert u in self.public
        self.server.user_sessions.pop(str(int(u)),None)
        x,info=self.client.reset(int(u))
        assert self.server.user_sessions[str(int(u))]['goal']['instruction_text']==self.public[u]
        assert self.client.get_instruction_text()=='Instruction: '+self.public[u]
        return x,self.client.get_available_actions()
    def step(self,cmd):
        name,v=self.parse(cmd)
        if name=='search':
            assert v is not None and v.strip()and not v.lower().strip().startswith('<')
        x,r,d,_=self.client.step(cmd)
        assert 0<=r<=1.0000001 and (d or r==0)
        return x,self.client.get_available_actions(),float(r),bool(d)
    def close(self):
        self.j.close();self.db.close()

