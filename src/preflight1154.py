"""Tokenization and action support check on already collected train histories."""
import sqlite3,sys
import student1154 as s
if __name__=='__main__':
    import cxlearn938 as l
    rows={m:s.a.read(m,j)for m,j in zip(s.a.MODES,sys.argv[1:],strict=True)}
    use=[i for i in range(240) if all(r[i]['win']for r in rows.values())]
    cases=[]
    for m,rr in rows.items():
        direct=seen=hits=after=0
        for i in use:
            ss=rr[i]['steps'];hist=[]
            for j,t in enumerate(ss):
                if j:hist.append((ss[j-1]['cmd'],t['obs']))
                if t['search']:
                    seen+=1
                    cue=s.cue(ss[0]['obs'],hist)
                    hits+=cue.endswith('try '+t['cmd'][6:]+'.')
                if t['cmd']not in t['menu']:continue
                direct+=1;after+=int(j>=10)
                cases.append((str(len(cases)),s.render(ss[0]['obs'],hist,t['menu'],'none'),t['cmd'],1.))
        print(m,len(use),direct,seen,hits,after)
    assert len(sys.argv)==4
    for name in ('o37','gr8','phi14','ms24'):
        tk=l.c.get_tokenizer(name)
        try:
            enc=l.tokenize(tk,[cases])
            print(name,l.summarize(enc),max(len(t[1])for t in enc[0]),tk.eos_token_id)
        except Exception as exc:print(name,'FAIL',str(exc)[:240])
