"""Check the selection arrays against the general task's combined human-annotation release."""
from pathlib import Path
from collections import defaultdict,Counter
import os,json,re
from rank2.mt_data import metadata,samples,SEL,sha
from rank2.mt_diagnose import strings
from rank2.mt_enroll import norm
from rank2.mt_stage import DATA
from rank2.mt_lock import verify
from rank2.decision import save
REV='2fc0874d85278d8c7e0807951e54d8422e7957e4'
HUMAN=DATA/'general/human.jsonl'
SOURCE='a36ebce10c9ea26f71449933721de3a87e27f6a5b09d96b5daa026eaf1d197ab'
URL=f'https://media.githubusercontent.com/media/wmt-conference/wmt25-general-mt/{REV}/data/wmt25-genmt-humeval.jsonl'

def escape(t):
    # WMT25, testset_jsonl_to_tsv_task1.py lines 274-279.
    fixed=t.replace('\t',' ').replace('\r',' ').strip()
    return re.sub(r'\s*\n\s*',lambda m:' \\n ',fixed)

def key(d,i,src,docs):
    return docs[i].split()[1],norm(src[i])

def join(data,callback=None):
    rows=defaultdict(list)
    for d in data:
        src=strings(d,f'sources/{d.lp}.txt');docs=strings(d,f'documents/{d.lp}.docs')
        text=[strings(d,f'system-outputs/{d.lp}/{s}.txt') for s in d.systems]
        for i in range(len(d.indices)):
            rows[key(d,i,src,docs)].append((d,i,src[i],[x[i] for x in text]))
    checks={d.key:Counter() for d in data};seen=set()
    pseudonyms=defaultdict(set)
    with HUMAN.open() as f:
        for line in f:
            # All numbers stay strings until checking mask membership and aligning the text.
            a=json.loads(line,parse_float=str,parse_int=str)
            doc,idx=a['doc_id'].rsplit('_#_',1)
            k=doc,norm(escape(a['src_text']))
            if k not in rows:continue
            a['src_text']=escape(a['src_text'])
            a['tgt_text']={s:escape(v) for s,v in a['tgt_text'].items()}
            options=[r for r in rows[k] if (r[0].key,r[1]) not in seen]
            if not options:continue
            def matches(r):
                d,_,_,out=r
                return sum(s in a['tgt_text'] and norm(a['tgt_text'][s])==norm(h) for s,h in zip(d.systems,out))
            d,i,src,text=max(options,key=matches)
            seen.add((d.key,i))
            g=checks[d.key];g['aligned']+=1
            g['source_exact']+=int(src==a['src_text'])
            for j,(s,h) in enumerate(zip(d.systems,text)):
                g['cells']+=1
                if s not in a['tgt_text'] or s not in a['scores']:
                    g['unavailable']+=1;continue
                g['target_exact']+=int(h==a['tgt_text'][s])
                g['target_normalized']+=int(norm(h)==norm(a['tgt_text'][s]))
                rec=a['scores'][s]
                g[f'n_ratings_{len(rec)}']+=1
                if len(rec)!=2:continue
                v=[float(r['score']) for r in rec]
                b=d.humans[:,i,j].tolist()
                g['same_order']+=int(v==b)
                g['same_ratings']+=int(sorted(v)==sorted(b))
                g['same_sum']+=int(sum(v)==sum(b))
                p,q=[r.get('annotator') for r in rec]
                if callback is not None:callback(d,i,j,p,q)
                g['same_id']+=int(p==q and p is not None)
                g['both_id']+=int(None not in (p,q))
                if s=='Shy':
                    g['shy_repeat']+=int(p==q and p is not None)
                    g['shy_count']+=1
                    g['shy_checked']+=int(sorted(v)==sorted(b) and h==a['tgt_text'][s])
                pseudonyms[d.key].update([p,q])
    for d in data:
        u=checks[d.key];u['enrolled']=len(d.indices);u['raters']=len(pseudonyms[d.key]-{None})
        print(d.lp,dict(u),flush=True)
    return checks

def main():
    assert sha(HUMAN)==SOURCE
    lock=verify()
    data=[d for d in samples('select') if d.unit=='esa' and d.year=='wmt25']
    assert len(data)==14 and all(lock['panels'][d.key]['fingerprint']==d.fingerprint() for d in data)
    checks=join(data)
    save(Path(os.environ['RANK_PRIVATE'])/'source_mt.json',dict(job=os.environ['SLURM_JOB_ID'],file=SOURCE,
        url=URL,stage='select',code=sha(Path(__file__)),lock=sha(SEL),panels=checks))
if __name__=='__main__':main()
