from wmt25_data import *
def check():
    reasons=Counter();records=Counter();bykey=Counter()
    with FILE.open() as f:
        for line in f:
            row=json.loads(line)
            for name,case in row['scores'].items():
                if name in NAMES:
                    bykey[(type(row['src_text']).__name__,type(row['tgt_text'][name]).__name__)]+=1
                for r in case:
                    tags=[e['severity'].lower() for e in r['errors']]
                    for key in (['all','target'] if name in NAMES else ['all']):
                        reasons.update((key,v) for v in tags if v not in {'major','minor'})
                        if not set(tags)<={'minor','major'}:records[key,tuple(sorted(set(tags)))]+=1
    print(reasons);print(records);print(bykey)
if __name__=='__main__':check()
