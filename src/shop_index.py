"""303 | Offline text interface for WebShop. Compute a deterministic, filtered catalogue and separate labels."""
from shop_world import (ROOT,RAW,SRC,OUT,HOME,accepted,h,sha,write,read,series,ranked,reward_api,norm,product)
from pathlib import Path
from collections import Counter
from decimal import Decimal
import os,sqlite3,time,random,sys,re,shutil,tempfile
import numpy as np,ijson,orjson,tantivy

def assemble(p,att):
    # Based on load_products, engine.py, with no reviews, ratings or images used. See Princeton MIT license.
    raw=p['pricing'] if 'pricing'in p else None
    vals=[100.] if not raw else [float(Decimal(re.sub(r'[^\d.]','',a)))for a in raw.split('$')[1:]][:2]
    if not vals:vals=[100.]
    price=vals[0] if len(vals)==1 else random.uniform(*vals)
    tag=f"\u0024{vals[0]}"+(f" to \u0024{vals[1]}" if len(vals)>1 else'')
    options={k.lower():[v['value'].strip().replace('/',' | ').lower() for v in arr]
             for k,arr in (p.get('customization_options')or{}).items() if arr is not None}
    facts=p['small_description']
    if not isinstance(facts,list):facts=[facts]
    item={k:p[k]for k in ('asin','category','product_category','name')}
    a=p['asin'];attrs=att[a]['attributes'] if a in att and 'attributes'in att[a]else ['DUMMY_ATTR']
    item.update(Title=p['name'],Description=p['full_description']or'',BulletPoints=facts,options=options,
          query=p['query'].lower().strip(),Attributes=attrs,price=price,Price=tag)
    opts=', and '.join(k+': '+', '.join(v)for k,v in options.items())
    contents=' '.join([item['Title'],item['Description'],(facts or [''])[0] or '',opts]).lower()
    screen=' '.join([contents,item['query'],item['product_category'],item['category'],' '.join(s or ''for s in facts[1:])])
    ok=accepted(screen) and all(accepted(a)for a in attrs if a)
    return item,contents,ok

def partition(goals,eligible,folder):
    # Official global ordering. Duplicates, unsuitable topics and training ASIN overlaps are removed after shuffling.
    held=set();texts=set();summary={}
    for split in ['test','dev','train']:
        stats=Counter();private={};public={};current=set()
        for i,e in enumerate(goals):
            if series(i)!=split:continue
            stats['total']+=1
            k=e['asin'];msg=e['instruction_text']
            if k not in eligible:stats['catalogue']+=1;continue
            if not accepted(msg):stats['topic']+=1;continue
            if k in held:stats['product_overlap']+=1;continue
            s=norm(msg.split(', and price lower than')[0])
            if s in texts:stats['duplicate']+=1;continue
            texts.add(s);current.add(k)
            u=f'{i:05d}'
            public[u]=msg;private[u]=e
            stats['kept']+=1;stats['options']+=bool(e['goal_options'])
        held.update(current)
        info=dict(counts=dict(stats),items=len(current),families=len({v['query']for v in private.values()}))
        p=folder/(split+'_public.json');y=folder/(split+'_goals.json')
        info['public']=write(p,public);info['private']=write(y,private)
        summary[split]=info
        print('population',split,info['counts'],info['items'],info['families'],flush=True)
    return summary
def build(small=False):
    suffix='_1000' if small else ''
    name='small' if small else 'full'
    home=HOME/('corpus_'+name)
    assert not home.exists()
    goal=reward_api()
    t=time.monotonic()
    raw=RAW/('items_shuffle'+suffix+'.json')
    inputs=[raw,RAW/('items_ins_v2'+suffix+'.json'),RAW/'items_human_ins.json']
    print('input sha',[(p.name,sha(p))for p in inputs],flush=True)
    tmp=Path(tempfile.mkdtemp(prefix='index303_'))
    db=sqlite3.connect(tmp/'goods.db')
    db.execute('PRAGMA journal_mode=OFF');db.execute('PRAGMA synchronous=OFF')
    db.execute('PRAGMA temp_store=MEMORY');db.execute('PRAGMA cache_size=-262144')
    db.execute('CREATE TABLE items(id TEXT PRIMARY KEY,data BLOB NOT NULL)')
    attr=orjson.loads(inputs[1].read_bytes());human=orjson.loads(inputs[2].read_bytes())
    schema=tantivy.SchemaBuilder()
    schema.add_text_field('text',tokenizer_name='en_stem')
    schema.add_text_field('asin',stored=True,tokenizer_name='raw')
    base=tmp/'search';base.mkdir()
    idx=tantivy.Index(schema.build(),path=str(base))
    writer=idx.writer(heap_size=128000000,num_threads=1)
    seen=set();eligible=set();listed=[];prices={};stats=Counter()
    random.seed(303)
    def show():print(dict(stats),round(time.monotonic()-t,2),flush=True)
    with raw.open('rb')as f:
        for p in ijson.items(f,'item',use_float=True):
            a=p['asin'];stats['read']+=1
            if a=='nan' or len(a)>10 or a in seen:stats['omit']+=1;continue
            seen.add(a)
            item,content,ok=assemble(p,attr)
            if a in human:
                listed.append(dict(**item,instructions=human[a]))
                prices[a]=item['price']
                if ok:eligible.add(a)
            if not ok:stats['excluded']+=1;continue
            db.execute('INSERT INTO items VALUES(?,?)',(a,orjson.dumps(item)))
            writer.add_document(tantivy.Document(asin=a,text=content))
            stats['indexed']+=1
            if stats['indexed']%50000==0:db.commit();show()
    db.commit();show()
    writer.commit();writer.wait_merging_threads()
    idx.reload();searcher=idx.searcher()
    assert searcher.num_docs==stats['indexed']
    for query in ['red cotton shirt','silver earrings','blue kitchen table']:
        hits=ranked(idx,searcher,query)
        assert len(hits)==len(set(hits))
        for k in hits:assert product(db,k)['asin']==k
        print('test query length',len(hits),h('|'.join(hits)),flush=True)
    goals=goal.get_human_goals(listed,prices)
    random.seed(233);random.shuffle(goals)
    print('number of goals',len(goals),flush=True)
    info=partition(goals,eligible,tmp)
    db.close()
    show()
    write(tmp/'index.json',dict(source=sha(Path(__file__)),shared=sha(ROOT/'src'/'shop_world.py'),
          counts=dict(stats),split=info,goals=len(goals),database=sha(tmp/'goods.db'),files={
          v.name:sha(v)for v in base.glob('*')if v.is_file()and 'lock'not in v.name}))
    shutil.copytree(tmp,home)
    assert sha(home/'index.json')==sha(tmp/'index.json')
    print('ready',home.name,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':build(sys.argv[1]=='small')

