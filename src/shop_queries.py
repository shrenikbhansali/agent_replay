"""303. Public search index. Produce query menus and first pages without any access to reward inputs."""
import re,os,sys,time
from collections import Counter
from shop_world import ROOT,RAW,OUT,HOME,accepted,norm,ranked,stripped,words,read,write,sha,connect,product
from pathlib import Path
FOLDER=HOME/'corpus_full'
METHODS=('specific','keywords','objects','short')
def public_item(p):
    # A search-result page contains only the identifier, title and price tag.
    # The options form a new observation after the page is opened.
    return {'title':p['Title'],'price':p['Price'],'options':p['options']}
def filename(split,kind):
    return OUT/f'catalogue303_{split}_{kind}.json'
def forms(doc,text):
    raw=stripped(text)
    def safe(s):return norm(s)or norm(raw)
    def keep(t):return t.is_alpha and not t.is_stop and len(t.text)>1
    content=' '.join(t.text for t in doc if keep(t)or t.like_num)
    obj=[t for t in doc if keep(t)and t.pos_ in ('PROPN','NOUN')]
    short=[t for t in obj if t.dep_ in ('ROOT','pobj','dobj','attr','conj','compound','nsubj','appos')]
    short=short[:4]if short else obj[:4]
    desc=' '.join(t.text for t in doc if keep(t)and t.pos_ in ('PROPN','NOUN','ADJ'))
    return dict(specific=safe(raw),keywords=safe(content),objects=safe(desc or content),
                short=safe(' '.join(t.text for t in short)or desc or content))
def generate(split):
    import spacy,tantivy
    tic=time.monotonic()
    assert split in ('train','dev','test')
    source=FOLDER/f'{split}_public.json'
    pub=read(source)
    info=read(FOLDER/'index.json')
    assert sha(source)==info['split'][split]['public'] and len(pub)==info['split'][split]['counts']['kept']
    nlp=spacy.load("en_core_web_sm",disable=['ner'])
    path=FOLDER/'search'
    index=tantivy.Index.open(str(path))
    searcher=index.searcher()
    assert searcher.num_docs==info['counts']['indexed']==918556
    con=connect(FOLDER)
    rows={};goods={};queries={};stat=Counter()
    docs=nlp.pipe([stripped(v)for v in pub.values()],batch_size=128)
    for i,((u,v),doc)in enumerate(zip(pub.items(),docs)):
        options=forms(doc,v)
        assert tuple(options)==METHODS
        results={}
        for method,terms in options.items():
            assert terms
            if terms not in queries:queries[terms]=ranked(index,searcher,terms)
            keys=queries[terms]
            results[method]=keys
            for k in keys:
                if k not in goods:goods[k]=public_item(product(con,k))
                assert set(goods[k])=={'title','price','options'}
            stat[method+'_returns']+=len(keys)
            stat[method+'_empty']+=int(not keys)
        rows[u]=dict(instruction=v,forms=options,results=results)
        if (i+1)%500==0:print(split,i+1,len(queries),len(goods),round(time.monotonic()-tic,2),flush=True)
    assert len(rows)==len(pub)
    stat['items']=len(goods);stat['tasks']=len(rows);stat['distinct_queries']=len(queries)
    sizes=[len(o)for g in goods.values()for o in g['options'].values()]
    stat['options']=sum(sizes);stat['max']=max(sizes)
    rec=dict(population=sha(FOLDER/'index.json'),public=sha(source),source=sha(Path(__file__)),shared=sha(ROOT/'src'/'shop_world.py'),counts=dict(stat))
    rec['tasks']=write(filename(split,'tasks'),rows)
    rec['items']=write(filename(split,'items'),goods)
    write(filename(split,'metadata'),rec)
    print('prepared',split,dict(stat),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':
    for split in sys.argv[1:]:generate(split)

