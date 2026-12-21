"""348. Public request stream and four SQL drafting procedures."""
from schema_load import ROOT,OUT,SRC,htxt
from shop_world import read,sha,write
import sys,json,zipfile,hashlib,re,collections
HOME=OUT/'learn348'
def hashed(s):return hashlib.sha256(s.encode()).hexdigest()
def code():
    return [ROOT/'src'/f for f in ('drafts.py','schema_load.py','shop_world.py')]+[ROOT/'notes'/'348_candidates_pre.md']
def plain(tables):
    return '\n'.join(k+'('+', '.join(x for x,y in z)+')'for k,z in tables)
def rich(tables,fks):
    out='\n'.join(k+'('+', '.join(x+' '+y for x,y in z)+')'for k,z in tables)
    if fks:out+='\nForeign keys: '+', '.join(a+' = '+b for a,b in fks)
    return out
def asks(q,tables,fks):
    a=plain(tables);b=rich(tables,fks)
    direct='Write a single SQLite SELECT statement that answers the question. Respond only with the query, without explanation or markdown.'
    end='\nQuestion: '+q+'\nSQL:'
    yield direct+'\nTables:\n'+a+end
    yield 'Translate this question to SQLite. Use exactly the table and column names below. Return one query only.\nSchema:\n'+b+end
    yield ('Question: '+q+'\n\nAvailable SQLite tables with their columns:\n'+b+
           '\n\nChoose the necessary tables and join keys. Check filters, grouping and sort direction carefully. Return exactly the requested columns. Output only one SQLite SELECT statement.')
    yield ('Produce one executable SQLite query per question.\nTables:\nAlbum(album_id, artist_id, title)\nArtist(artist_id, name)\n'
           'Question: Which artists have more than two albums?\nSQL: SELECT a.name FROM Artist AS a JOIN Album AS b ON a.artist_id = b.artist_id GROUP BY a.artist_id HAVING count(*) > 2;\n'
           'Tables:\n'+a+end)
def schema():
    catalogs=read(OUT/'catalog_train.json')
    assert sha(SRC)=='00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b'
    with zipfile.ZipFile(SRC)as f:
        ref={s['db_id']:s for s in json.loads(f.read('spider_data/tables.json'))}
    result={}
    for db,item in catalogs.items():
        s=ref[db];names=s['table_names_original'];assert names==item['originals']
        def key(i):
            j,col=s['column_names_original'][i]
            assert j>=0
            return names[j]+'.'+col
        result[db]=dict(tables=list(zip(names,item['columns'])),fks=[(key(i),key(j))for i,j in s['foreign_keys']])
    return result
def package():
    data=read(OUT/'requests_train.json')
    fields=schema();assert len(data)==7000 and len(fields)==140
    rend={};work={};seen=set();dups=[]
    cuts={'stream':[],'dev':[]}
    for j,db,q in data:
        if (db,q)in seen:dups.append(j);continue
        seen.add((db,q));u=str(j)
        split='dev'if int(hashed('348|'+db),16)%5==0 else'stream'
        cuts[split].append(u)
        parts=[]
        for text in asks(q,**fields[db]):
            k=htxt(text);rend[k]=text;parts.append(k)
        assert len(set(parts))==4
        work[u]=dict(db=db,q=q,actions=parts)
    cuts['stream'].sort(key=lambda u:hashed('348|q|'+u))
    g=[{work[u]['db']for u in ids}for ids in cuts.values()]
    assert g[0].isdisjoint(g[1])and len(work)==6991
    assert not(HOME/'manifest.json').exists()
    src=code()+[OUT/'requests_train.json',OUT/'catalog_train.json']
    sig=write(HOME/'prompts.json',rend)
    meta=dict(src={s.name:sha(s)for s in src},table=sha(SRC),prompts=sig,groups=list(map(len,g)),dups=dups,work=work,fields=fields,**cuts)
    key=write(HOME/'manifest.json',meta)
    print('prompts',key,len(work),list(map(len,cuts.values())),list(map(len,g)),len(rend),max(map(len,rend.values())),flush=True)
def public():
    v=read(HOME/'manifest.json')
    assert sha(HOME/'prompts.json')==v['prompts']
    for p in code()+[OUT/'requests_train.json',OUT/'catalog_train.json']:assert sha(p)==v['src'][p.name]
    return v
if __name__=='__main__':package()
