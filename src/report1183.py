"""Combine narrow-prefix and strict trained evidence only after equality of command languages on every token trace."""
import sqlite3,sys
from pathlib import Path
import report1171 as base
import echo1183 as e
from bxproof import ROOT,tasks,load,sha,freeze,confirm
def report(tags):
    b=base.b;old=b.OUT;original=base.tasks
    audits={};vocab={}
    def audited(requested,worker):
        assert worker=='buyer1171'
        for label in ('echo1183','buyer1171'):
            for task in tasks(requested,label):
                job=task['job'];m,arm,*_=task['args']
                if label=='echo1183':
                    b.OUT=e.OUT;b.pins=e.pins
                else:
                    if arm=='base':continue
                    b.OUT=old;b.pins=e.PINS
                    r,rec=confirm(old,task)
                    if m not in vocab:vocab[m]=b.l.c.get_tokenizer(m)
                    tk=vocab[m];counts={}
                    for v in ('none','cue'):
                        rows=b.readrows(old/job/(v+'.jsonl.gz'));n=0
                        for g in rows:
                            for x in g['steps']:
                                y=x['ids'];menu={'clickables':[]}
                                a=e.ORIGINAL(tk,y,menu);c=e.parse(tk,y,menu)
                                assert a==c and a[0]==x['cmd'],('rerun with corrected controller',job,v)
                                n+=1
                        assert n==r['metrics'][v]['actions'];counts[v]=n
                    audits[job]=counts
                yield task
    base.tasks=audited
    try:out=base.report(tags)
    finally:
        b.OUT=old;b.pins=e.PINS;base.tasks=original
    out['sources'].update({p.name:sha(p)for p in (Path(__file__),e.PLAN,Path(e.__file__))})
    out['checked_unchanged']=audits
    for job,v in out['runs'].items():
        print(job,v['args'][:3],[(v['score'][k]['success'],round(v['score'][k]['reward'],4)) for k in ('none','cue')])
    return out
if __name__=='__main__':
    name,*tags=sys.argv[1:]
    e.test()
    freeze(e.OUT/(name+'.json'),report(tags))
