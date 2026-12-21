"""Original WebShop catalogue conversion with human instructions withheld."""
import sqlite3,random,collections,os,json,ast,sys,time,tempfile,shutil,re,contextlib,io
from decimal import Decimal
from index506 import (ROOT,RAW,SRC,sha,h,Path,read,FOLDER,DEST as BEFORE)
from shop_world import HOME
HERE=ROOT/'results/program/508'
DOC=ROOT/'notes/508_pre.md'
FILE=HOME/'source508'
ENGINE=SRC/'web_agent_site/engine/engine.py'
ENV=SRC/'web_agent_site/envs/web_agent_text_env.py'
def pin():
    assert sha(ENGINE)=='9b86ffc82951124f5c4a7eb8103de14100dbee11ba8869951ed6fb8feaeef804'
    assert sha(ENV)=='f4efee238c2a69ad76ff5372716a16051c67ea0351c7006491834822ea9afda3'
    return {str(k.relative_to(ROOT)):sha(k)for k in (Path(__file__),ENGINE,ENV,DOC,BEFORE/'support.json',BEFORE/'audit.json',
           SRC/'search_engine/convert_product_file_format.py',ROOT/'src/shop_world.py',ROOT/'env/shop-7798824.sha256')}
def load(loc):
    pr=read(BEFORE/'audit.json')
    for f in ['items_shuffle.json','items_ins_v2.json']:
        assert sha(RAW/f)==pr['raw']['webshop/data/'+f]
    hidden=loc/'empty.json';hidden.write_text('{}')
    select=ast.parse(ENGINE.read_text())
    funcs=[v for v in select.body if isinstance(v,ast.FunctionDef)and v.name in
            ('clean_product_keys','load_products','generate_product_prices')]
    assert len(funcs)==3
    mod=dict(random=random,Decimal=Decimal,json=json,re=re,defaultdict=collections.defaultdict,tqdm=lambda x,**k:x,
        DEFAULT_ATTR_PATH=str(RAW/'items_ins_v2.json'),HUMAN_ATTR_PATH=str(hidden))
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(ENGINE),'exec'),mod)
    random.seed(303)
    a,b,c,_=mod['load_products'](str(RAW/'items_shuffle.json'),human_goals=True)
    assert len(a)==len(b)==len(c)==1181430
    return a,c
def contents(p):
    opts=', and '.join(k+': '+', '.join(vals)for k,vals in p['options'].items())
    return ' '.join([p['Title'],p['Description'],p['BulletPoints'][0],opts]).lower()
def put(p,doc):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x')as out:json.dump(doc,out,sort_keys=True,allow_nan=False,separators=(',',':'))
    return sha(p)
def store(loc):
    import orjson,ijson
    tic=time.time();pins=pin()
    missing=set(read(BEFORE/'support.json')['gap'])
    with (RAW/'items_shuffle.json').open('rb')as inp:
        absent={k for i,k in enumerate(ijson.items(inp,'item.asin'))if i in missing}
    assert len(absent)==60
    start=time.time();print('missing ids read',start-tic)
    entries,prices=load(loc)
    print('parsed',len(entries),time.time()-start)
    f=loc/'goods.db'
    con=sqlite3.connect(f,uri=True)
    con.execute('PRAGMA journal_mode=OFF');con.execute('PRAGMA synchronous=OFF')
    con.execute('PRAGMA cache_size=-262144')
    con.execute('create table items(id TEXT PRIMARY KEY, pos INTEGER NOT NULL, data BLOB NOT NULL)')
    stat=collections.Counter()
    for i,p in enumerate(entries):
        assert 'instructions'not in p
        key=p['asin']
        if key in absent:
            stat['missing']+=1
            s=contents(p)
            stat['missing_empty']+=int(not s.strip())
            stat['missing_nonascii']+=int(not s.isascii())
            stat['missing_empty_id']+=int(not key.strip())
            stat['missing_no_word']+=int(not re.search(r'\w',s))
        item={k:p[k]for k in ('asin','category','query','product_category','name','Title','Description','BulletPoints',
                'Price','pricing','options','Attributes','Reviews','Rating')}
        assert not item['Reviews'] and item['Rating']=='N.A.'
        item.update(MainImage='',option_to_image={k:''for k in p['option_to_image']},price=prices[key])
        con.execute('insert into items values(?,?,?)',(key,i,orjson.dumps(item)))
        if i%100000==0:
            con.commit()
            if i%300000==0:print('store',i,time.time()-tic)
    con.commit()
    assert sha(FOLDER/'goods.db')==read(FOLDER/'index.json')['database']
    con.execute('attach database ? as old',('file:'+str(FOLDER/'goods.db')+'?mode=ro&immutable=1',))
    diff=collections.Counter()
    for original,earlier in con.execute('select a.data,b.data from old.items b join main.items a on b.id=a.id'):
        p=orjson.loads(original);e=orjson.loads(earlier);stat['compared']+=1
        for k,v in e.items():
            if p[k]!=v:diff[k]+=1
    con.close();print('diff',diff,stat)
    assert stat['compared']==918556
    FILE.mkdir(parents=True,exist_ok=False)
    db=FILE/f.name;shutil.copyfile(f,db)
    print(put(HERE/'products.json',dict(pins=pins,job=os.environ['SLURM_JOB_ID'],full=len(entries),timing=time.time()-tic,
              token=sha(db),diff=dict(diff),audit=dict(stat))))
if __name__=='__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory()as loc:store(Path(loc))
