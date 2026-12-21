"""Compare ranks without reading goal ASIN, options or reward for any request."""
import sqlite3,os,sys,tempfile,zipfile,time,shutil,collections,statistics
from fetch506 import DATA,files,validate,REV
from shop_world import ROOT,Path,json,read,sha,h,RAW,SRC,connect,ranked
from shop_queries import METHODS,FOLDER,filename
DEST=ROOT/'results/program/506'
LOG=ROOT/'logs/fetch506.txt'
LIB='pyserini/resources/jars/anserini-0.14.3-fatjar.jar'
def package(loc,full=True):
    loc=Path(loc)
    ref={DATA/f:g for g,f in [v.split() for v in LOG.read_text().splitlines()]}
    wheel=DATA/'pyserini-0.17.0-py3-none-any.whl'
    if full:
        assert len(ref)==19
        for f,url,r in files():assert validate(f,r)==ref[f]
    else:assert sha(wheel)==ref[wheel]
    with zipfile.ZipFile(wheel)as z:z.extract(LIB,loc)
    d,f=(ROOT/'env/shop506.wheels').read_text().strip().split()
    p=ROOT/f
    assert sha(p)==d and p.parent==ROOT/'.bench/shop506'
    with zipfile.ZipFile(p)as z:
        assert all(not Path(k).is_absolute()and '..'not in Path(k).parts for k in z.namelist())
        z.extractall(loc)
    sys.path.insert(0,str(loc))
    os.environ['JAVA_HOME']='/usr/lib/jvm/jre-17'
    os.environ['JVM_PATH']=os.environ['JAVA_HOME']+'/lib/server/libjvm.so'
    os.environ['CLASSPATH']=str(loc/LIB)
    import jnius_config
    jnius_config.add_options('-Xmx6g','-XX:ActiveProcessorCount=3','-Djava.awt.headless=true')
    import jnius
    return jnius.autoclass('io.anserini.search.SimpleSearcher')(str(DATA/'indexes'))
def inputs():
    doc=read(DATA/'meta.json')
    assert doc['sha']==REV
    raw={}
    for r in doc['siblings']:
        name=r['rfilename']
        if name.startswith('webshop/data/')and Path(name).name in ('items_shuffle.json','items_ins_v2.json','items_human_ins.json'):
            raw[name]=validate(RAW/Path(name).name,r)
    assert len(raw)==3
    meta=read(filename('train','metadata'))
    p=FOLDER/'train_public.json'
    assert sha(p)==meta['public'] and meta['tasks']==sha(filename('train','tasks'))
    assert meta['population']==sha(FOLDER/'index.json')
    doc=read(FOLDER/'index.json')
    assert sha(FOLDER/'goods.db')==doc['database'] and all(sha(FOLDER/'search'/k)==d for k,d in doc['files'].items())
    x=read(filename('train','tasks'))
    assert {k:z['instruction']for k,z in x.items()}==read(p)
    assert len(x)==meta['counts']['tasks'] and min(map(int,x))>=1500
    ids=sorted(x,key=lambda k:h('506'+k))[:256]
    return raw,{k:x[k] for k in ids},meta
def lucene(w,q,verify=False):
    assert q and q.split()[0]not in ('<r>','<a>','<c>','<q>')
    hits=w.search(' '.join(q.split()),50)
    ids=[k.docid for k in hits]
    assert len(ids)<=50 and len(set(ids))==len(ids)and all(isinstance(k,str)for k in ids)
    if verify:
        for k in ids:
            obj=json.loads(w.document(k).get('raw'))
            assert obj['id']==k
    return ids
def measure(u,t):
    return [int(u[:1]==t[:1]),int(u==t),len(set(u)&set(t))]
def report(data):
    def group(values):
        return dict(n=len(values),**{k:statistics.mean(v[k]for v in values)for k in values[0]if k not in ('id','method')})
    return {m:group([r for r in data if m=='all'or r['method']==m])for m in ('all',*METHODS)}
def run(loc):
    import tantivy
    start=time.time()
    raw,x,m=inputs();print('input',len(x),time.time()-start)
    j=package(loc);n=j.getTotalNumDocuments()
    print('documents',n,time.time()-start)
    index=tantivy.Index.open(str(FOLDER/'search'))
    engine=index.searcher()
    assert engine.num_docs==918556
    db=connect(FOLDER);traces=[];values=[]
    for i,(u,e)in enumerate(x.items()):
        for mth in METHODS:
            q=e['forms'][mth];t=ranked(index,engine,q);assert e['results'][mth]==t
            z=lucene(j,q,i<4)
            kept=[v for v in z if db.execute('select 1 from items where id=?',(v,)).fetchone()]
            a,b=z[:10],kept[:10]
            rec=dict(id=u,method=mth,removed=len(a)-len(set(a)&set(b)),under=int(len(b)<10))
            for key,comparison in [('raw',measure(a,t)),('kept',measure(b,t)),('screen',measure(a,b))]:
                for k,v in zip(('first','exact','common'),comparison):rec[key+'_'+k]=v
            values.append(rec)
            traces.append([u,mth,h(q),t,z,kept])
        if not(i+1)%64:print('queries',len(values),time.time()-start)
    db.close();j.close()
    assert len(traces)==1024
    sources=[Path(__file__),ROOT/'src/fetch506.py',ROOT/'src/shop_queries.py',ROOT/'src/shop_world.py',ROOT/'notes/506_pre.md',
          LOG,DATA/'meta.json',ROOT/'env/shop506.wheels',SRC/'web_agent_site/engine/engine.py',SRC/'requirements.txt']
    full=dict(rows=values,ids=traces,docs=n,metadata=m,raw=raw,sources={str(v.relative_to(ROOT)):sha(v)for v in sources},
              stats=report(values),wall=time.time()-start)
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/'audit.json').open('x')as f:json.dump(full,f,sort_keys=True,separators=(',',':'))
    print(full['stats']['all'])
if __name__=='__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory()as d:run(d)
