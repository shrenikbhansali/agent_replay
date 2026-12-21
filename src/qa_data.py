"""Pinned paired-version benchmarks, blind serialization and deterministic ordering."""
from stats_io import *
import random
import gzip
import string
from collections import Counter

DEST=ROOT/'external/qa-v1'
SPLITS={'hellaswag':('hellaswag','data/validation'),'arc-c':('arc','ARC-Challenge/test'),
        'arc-e':('arc','ARC-Easy/test'),'openbook':('openbook','main/test'),
        'winogrande':('winogrande','winogrande_xl/validation'),'boolq':('boolq','data/validation'),
        'mnli-m':('glue','mnli/validation_matched'),'mnli-mm':('glue','mnli/validation_mismatched')}
LETTERS=string.ascii_uppercase
ORDERS=['native','shuffle']


def question(k,row):
    if k=='hellaswag':
        return 'Choose the most plausible continuation.\n'+row['ctx'],row['endings'],int(row['label'])
    if k in ('arc','openbook'):
        c=row['choices']
        labels=list(c['label'])
        assert len(set(labels))==len(labels)==len(c['text'])
        return row['question' if k=='arc' else 'question_stem'],c['text'],(labels.index(row['answerKey']) if row['answerKey'] in labels else -1)
    if k=='winogrande':
        return 'Fill in the blank.\n'+row['sentence'],[row['option1'],row['option2']],int(row['answer'])-1
    if k=='boolq':
        assert type(row['answer'])==bool
        return row['passage']+'\nQuestion: '+row['question'].rstrip('?')+'?',['No','Yes'],int(row['answer'])
    if k=='glue':
        return ('Does the premise entail the hypothesis, leave it undetermined, or contradict it?\nPremise: '+row['premise']+
                '\nHypothesis: '+row['hypothesis']),['Entailment','Neutral','Contradiction'],int(row['label'])
    raise KeyError(k)


def render(q,options,perm):
    return ('Answer with only the letter of the correct option.\n'+q.strip()+'\n'+
            '\n'.join(LETTERS[j]+'. '+options[i].strip() for j,i in enumerate(perm)))


def records(path):
    with gzip.open(DEST/path,'rt') as f:
        for s in f:yield json.loads(s)


def generate():
    sys.path.insert(0,str(ROOT/'.parquet'))
    import pyarrow.parquet as pq
    DEST.mkdir(exist_ok=True,parents=True)
    def put(f,obj):
        f.write((json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n').encode())
    summary=[]
    # The only writing pass, one independent RNG stream per instance and no draws from the answer.
    with gzip.GzipFile(str(DEST/'keys.jsonl.gz'),'wb',mtime=0) as key, \
         gzip.GzipFile(str(DEST/'native.jsonl.gz'),'wb',mtime=0) as orig, \
         gzip.GzipFile(str(DEST/'shuffle.jsonl.gz'),'wb',mtime=0) as shuffle:
        for name,(k,part) in SPLITS.items():
            manifest=load(ROOT/'env'/f'qa_{k}.json')
            file,=[p for p in manifest['files'] if p.startswith(part+'-') and p.endswith('.parquet')]
            raw=ROOT/'external/qa'/k/file
            assert digest(raw)==manifest['files'][file]['sha256']
            rows=pq.read_table(raw).to_pylist()
            counts=Counter()
            for i,row in enumerate(rows):
                q,options,gold=question(k,row)
                uid=name+'/'+str(i)
                if gold not in range(len(options)):
                    counts['bad_key']+=1
                    continue
                assert len(options)>=2 and all(opt.strip() for opt in options) and q.strip()
                counts['n']+=1
                counts['choices'+str(len(options))]+=1
                counts['duplicate_options']+=int(len(set(opt.strip() for opt in options))<len(options))
                put(key,dict(uid=uid,gold=gold,n=len(options)))
                a=list(range(len(options)))
                put(orig,dict(uid=uid,perm=a,text=render(q,options,a)))
                random.Random('checkpoint-v1/'+uid).shuffle(a)
                counts['fixed_order']+=int(a==list(range(len(options))))
                put(shuffle,dict(uid=uid,perm=a,text=render(q,options,a)))
            summary.append(dict(task=name,source=len(rows),**counts))
            print(summary[-1])
    write('qa_inputs.csv',summary)
    snap={p.name:digest(p) for p in DEST.glob('*.jsonl.gz')}
    (DEST/'hashes.json').write_text(json.dumps(snap,indent=2)+'\n')


if __name__=='__main__':generate()
