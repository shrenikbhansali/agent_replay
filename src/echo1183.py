"""A narrow optional command prefix for an instruction echo, plus a token-level audit."""
import sys,os,sqlite3,json,re
from pathlib import Path
from types import SimpleNamespace
import buyer1171 as b
from bxproof import ROOT,sha,tasks,confirm,freeze
OUT=ROOT/'results/program/1183'
PLAN=ROOT/'notes/1183_pre.md'
ORIGINAL=b.parse
PINS=b.pins
def pins(m):
    paths=[Path(__file__),PLAN,Path(b.__file__),ROOT/'src/bxproof.py']
    return dict(PINS(m),**{str(p.relative_to(ROOT)):sha(p)for p in paths})
def normalize(text):
    return re.sub(r'^(?i:issue)[ \t]+(?=(?:click|search)\[)','',text,count=1)
def parse(tk,y,menu):
    pair=ORIGINAL(tk,y,menu)
    if pair[0]!='invalid[]':return pair
    z=b.l.c.decoded(tk,y[:-1]if y[-1]==tk.eos_token_id else y).strip()
    first=z.splitlines()[0].strip()if z else ''
    clean=normalize(first)
    if clean==first:return pair
    # Reapply the complete original validator using the very same first-line string.
    proxy=SimpleNamespace(eos_token_id=tk.eos_token_id,decode=lambda *a,**kw:clean)
    return ORIGINAL(proxy,y,menu)
def test():
    assert normalize('Issue search[shoes]')=='search[shoes]'
    assert normalize('issue click[buy now]')=='click[buy now]'
    assert normalize('ISSUE  click[abc]')=='click[abc]'
    for cmd in ('xIssue click[item]','IssueClick[item]','issue\nsearch[x]','issue Search[x]',
                'click[issue again]','search[issue pin]','Issue unknown[]','issue: search[a]'):
        assert normalize(cmd)==cmd
    for inp,legal in [('Issue search[shoes]',True),('issue click[there]',False),('Issue click[here]',True),
                     ('issue search[<a>]',False),('Issue search[a] and click',False),('Issue search[ ]',False)]:
        fake=SimpleNamespace(eos_token_id=1,decode=lambda *a,**kw:inp)
        assert parse(fake,[3,1],dict(clickables=['here']))[1]==legal
def audit(name,tags):
    data={};tokens={}
    for t in tasks(tags,'buyer1171'):
        r,rec=confirm(b.OUT,t)
        job=t['job'];m=rec['model']
        assert r['pins']==PINS(m)and t['args']==r['args']
        if m not in tokens:tokens[m]=b.l.c.get_tokenizer(m)
        tk=tokens[m];vals={}
        for mode in ('none','cue'):
            rr=b.readrows(b.OUT/job/(mode+'.jsonl.gz'))
            assert r['metrics'][mode]==b.metrics(rr)
            changed=echo=games=0
            for g in rr:
                altered=False
                for x in g['steps']:
                    y=x['ids']
                    # Command spelling can be checked without page contents. Any candidate
                    # change triggers a complete rerun with the actual menu.
                    menu=dict(clickables=[])
                    old=ORIGINAL(tk,y,menu);new=parse(tk,y,menu)
                    assert old[0]==x['cmd']
                    if old!=new:
                        changed+=1;altered=True
                    z=b.l.c.decoded(tk,y[:-1]if y[-1]==tk.eos_token_id else y).strip()
                    echo+=int(normalize(z)!=z)
                games+=int(altered)
            vals[mode]=dict(commands=r['metrics'][mode]['actions'],games=len(rr),changes=changed,affected=games,echo=echo)
        data[job]=dict(rec,audit=vals)
        print(t['args'],vals,flush=True)
    assert data
    freeze(OUT/(name+'.json'),dict(runs=data,code=sha(Path(__file__)),plan=sha(PLAN),job=os.environ['SLURM_JOB_ID']))
def setup():
    test();b.OUT=OUT;b.pins=pins;b.parse=parse
if __name__=='__main__':
    op=sys.argv[1];test()
    if op=='audit':audit(sys.argv[2],sys.argv[3:])
    elif op=='test':print('command and refusal tests passed')
    else:
        assert op in ('run','check');setup()
        if op=='check':b.run(sys.argv[3:],sys.argv[2],True)
        else:b.run(sys.argv[2:],os.environ['SLURM_JOB_ID'],False)
