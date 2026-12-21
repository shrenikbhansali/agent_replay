"""Metadata check before using XNLI. No evaluation or benchmark text output."""
from collections import Counter,defaultdict
from pathlib import Path
import zipfile,io,json,hashlib,csv
root=Path(__file__).resolve().parents[1]
path=root/'external/xnli-v1/XNLI-1.0.zip'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='4ba1d5e1afdb7161f0f23c66dc787802ccfa8a25a3ddd3b165a35e50df346ab1'
with zipfile.ZipFile(path) as arc:
    with arc.open('XNLI-1.0/xnli.test.tsv') as f:
        groups=defaultdict(list)
        r=csv.DictReader(io.TextIOWrapper(f,encoding='utf8'),delimiter='\t',quoting=csv.QUOTE_NONE)
        for x in r:
            assert None not in x and None not in x.values()
            groups[x['language']].append(x)
ref=groups['en']
key=lambda row:(row['pairID'],row['gold_label'])
for lang in sorted(groups):
    current=groups[lang]
    print(lang,len(current),len({x['pairID'] for x in current}),len({x['sentence1'] for x in current}),
          len({(x['sentence1'],x['sentence2'])for x in current}),sum(not x['sentence1'] or not x['sentence2'] for x in current),
          len(set(map(key,ref))^set(map(key,current))),sum(key(a)!=key(b) for a,b in zip(ref,current)))
print(Counter(x['gold_label'] for x in ref),Counter(x['genre'] for x in ref))
for suffix in ('tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt'):
    out=defaultdict(list)
    for p in sorted((root/'models').glob('olmo*')):
        out[hashlib.sha256((p/suffix).read_bytes()).hexdigest()].append(p.name)
    print(suffix,dict(out))
