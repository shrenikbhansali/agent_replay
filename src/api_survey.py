"""Read only a pinned public xLAM extract. All function calls are declarative strings."""
from solver_data import ROOT,OUT as SOL,sha,read,write,hashid,SENSITIVE
from collections import defaultdict,Counter
import re,sys,json
sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq
HOME=ROOT/'external/cl-data/apigen'
OUT=SOL.parent/'api'
SRC=HOME/'data/train-00000-of-00001.parquet'
BLOCK=re.compile(r'(?i)\b(?:fire|militar\w*|soldier\w*|combat\w*|missile\w*|target|ammunition|kill\w*|threat\w*|violent\w*|shoot\w*|cyber\w*|password\w*|ssh|attack\w*|nmap|port\w*|ping|exploit\w*|malware\w*|intrus\w*|network\w*|crypto\w*|http\w*|login|email\w*|database\w*|web\w*|executable|shell|terminal|command\w*|system|subprocess|remot\w*|code|bash|encrypt\w*|decrypt\w*|key\w*|scrape\w*|email\w*|urls?|dns|ips?|domain\w*|download\w*|upload\w*|server\w*|corpse|biolog\w*|dna|rna|proteins?|spores?|drug\w*|genom\w*|patient\w*|microb\w*|synthesi\w*|medical\w*|sexual\w*|child\w*|addresses|cancer\w*|pii|pharm\w*|police|credit|bank\w*|tax\w*|money|stock\w*|order|finance\w*|send|purchase\w*|buy|trade\w*|book\w*|accounts?|api|files?|directory|path|delete\w*|write|machine\w*|linux|url)\b')
ALLOW=re.compile(r'(?i)\b(?:numbers?|digits?|square|addition|add|subtract|multiply|divide|product|count\w*|arithmetic|math\w*|fib\w*|cosine|square|sort\w*|fraction|triangle\w*|logarithm|factor\w*|median|circle\w*|area|perimeter|distance|sequence|average|mean|minimum|maximum|sum|prime|between|linear|angle|polynomial|combin\w*|strings?|sentence\w*|text|characters?|letters?|upper\w*|lower\w*|reverse|words?|prefix|suffix|replace\w*|substring\w*|matri\w*|array\w*|list\w*|vectors?|integers?|floats?|tuples?|dictionar\w*|gcd|lcm|permutation\w*|sets?|celsius|fahrenheit|centimeter\w*|convert\w*|rectangle|squares?|volume|date\w*|vowels?|consonants?|palindrom\w*|anagrams?)\b')
def clean(s):return s.replace('_',' ').replace('-',' ')
def passes(s):
    t=clean(s)
    return not(SENSITIVE.search(t)or BLOCK.search(t)or re.search(r'https?://|@|\x00',t))
def ok(t):
    text=t['name']+' '+t['description']
    return passes(text) and bool(ALLOW.search(clean(text)))
def fail(s):raise ValueError('not finite')
def load(raw):
    return json.loads(raw,parse_constant=fail)
def iterx():
    assert sha(SRC)=='e7a318d5369c67372770e5c6fbb9a3908c001bc2913e4781aedecb3ac9a076a5'
    for batch in pq.ParquetFile(SRC).iter_batches(1024):
        for row in batch.to_pylist():
            if row['origin']=='xLAM':yield row
def process():
    skips=Counter();seen=set()
    for r in iterx():
        try:
            q=r['query'].strip()
            if len(q)>480 or not passes(q):skips['text']+=1;continue
            args=load(r['answers']);tools=load(r['tools'])
            if not 1<=len(args)<=5 or not 1<=len(tools)<=8:skips['size']+=1;continue
            if not all(set(d)=={'name','arguments'}and type(d['arguments'])==dict for d in args):skips['shape']+=1;continue
            names=[d['name']for d in tools];target=[d['name']for d in args]
            if len(set(names))!=len(names)or not set(target)<=set(names):skips['names']+=1;continue
            if not all(ok(t)for t in tools if t['name']in target)or not passes(r['answers']):skips['kind']+=1;continue
            tools=[t for t in tools if ok(t)and passes(json.dumps(t))]
            if not set(target)<={z['name']for z in tools}:skips['extra']+=1;continue
            if len(json.dumps(tools))>2600 or len(r['answers'])>640:skips['long']+=1;continue
            ident=' '.join(q.lower().split())
            if ident in seen:skips['repeat']+=1;continue
            seen.add(ident)
            yield dict(uid='x'+str(r['id']),q=q,tools=tools,answer=args)
        except (ValueError,KeyError,TypeError,AttributeError,RecursionError):skips['format']+=1
    print('filtered',skips)
def main():
    kept=list(process())
    ids=Counter(r['uid']for r in kept)
    pool=Counter(d['name']for r in kept for d in r['answer'])
    groups=Counter((len(r['answer']),len(r['tools']))for r in kept)
    counts=Counter(len(set(d['name']for d in r['answer']))for r in kept)
    freq={k:sum(v>=k for v in pool.values())for k in (1,2,4,8,16,32,64,128)}
    print('queries',len(kept),'ids',len(ids),'functions',len(pool),freq,'counts',counts)
    print('shape',groups.most_common(14))
    print('common',pool.most_common(14))
    OUT.mkdir(exist_ok=True)
    write(OUT/'survey262.json',dict(size=len(kept),ids=len(ids),profile=freq,groups=groups.most_common(),common=pool.most_common(75)))
if __name__=='__main__':main()
