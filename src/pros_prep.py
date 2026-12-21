"""Separate CPU pass for public test keys and prompt records, before randomized assignment."""
from stats_io import *
from pros_paths import *
import random
import gzip
import qa_data
from collections import Counter


def decode(k,row,uid):
    if k=='race':
        options=row['options']
        a=row['answer'].strip()
        key=qa_data.LETTERS.index(a) if len(a)==1 and a in qa_data.LETTERS else -1
        clean=row['article'].strip() and row['question'].strip()
        return row['article']+'\nQuestion: '+row['question'] if clean else '',options,key
    if k=='sciq':
        base=[row[f'distractor{j}'] for j in range(1,4)]+[row['correct_answer']]
        order=list(range(len(base)))
        random.Random('sciq-402131/'+uid).shuffle(order)
        return row['question'],[base[j] for j in order],order.index(3)
    if k=='csqa':return qa_data.question('arc',row)
    if k in ('anli','snli'):
        q,options,key=qa_data.question('glue',row)
        return q if row['premise'].strip() and row['hypothesis'].strip() else '',options,key
    raise KeyError(k)


def run():
    sys.path.insert(0,str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    DEST.mkdir(exist_ok=True,parents=True)
    tables=[];skips=[]
    def put(f,obj):f.write((json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    with gzip.GzipFile(str(DEST/'prompts.jsonl.gz'),'wb',mtime=0) as prompts, \
         gzip.GzipFile(str(DEST/'keys.jsonl.gz'),'wb',mtime=0) as keys:
        for split,(k,part) in SPLITS.items():
            header=load(ROOT/'env'/f'qa_{k}.json')
            path,=[p for p in header['files'] if p.startswith(part+'-') and p.endswith('.parquet')]
            raw=ROOT/'external/qa'/k/path
            assert digest(raw)==header['files'][path]['sha256']
            data=pq.read_table(raw).to_pylist()
            seen=set()
            count=Counter(total=len(data),invalid=0,empty=0,dup_option=0,duplicate=0,ready=0)
            for j,row in enumerate(data):
                uid=split+'/'+str(j)
                q,a,g=decode(k,row,uid)
                assert 2<=len(a)<=5
                reason='invalid' if g not in range(len(a)) else ('empty' if not q.strip() or not all(s.strip() for s in a) else '')
                if reason:
                    skips.append(dict(uid=uid,reason=reason))
                    count[reason]+=1
                    continue
                count['dup_option']+=int(len({s.strip() for s in a})<len(a))
                text=qa_data.render(q,a,range(len(a)))
                count['duplicate']+=text in seen;seen.add(text)
                put(prompts,dict(uid=uid,n=len(a),text=text))
                put(keys,dict(uid=uid,gold=g))
                count['ready']+=1
            tables.append(dict(split=split,**count))
            print(split,dict(count))
    write('pros_inputs.csv',tables)
    if skips:write('pros_drops.csv',skips)
    status={p.name:digest(p) for p in DEST.glob('*.jsonl.gz')}
    print(status);(DEST/'prepared.json').write_text(json.dumps(status,indent=2)+'\n')


if __name__=='__main__':run()
