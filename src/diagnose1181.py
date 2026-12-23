"""Offline program-format audit on the existing AppWorld development screen. No code execution."""
import ast,collections,gzip,json,sys,os
from pathlib import Path
import agent1181 as a
from bxproof import sha,load,freeze,ROOT
import program1180 as p
from apptext1181 import digest,OUT
def summary(text,docs):
    c=collections.Counter()
    try:tree=ast.parse(text)
    except (SyntaxError,ValueError,RecursionError):return dict(unparsed=1)
    for x in ast.walk(tree):
        if isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute):
            f=x.func
            if isinstance(f.value,ast.Attribute)and isinstance(f.value.value,ast.Name)and f.value.value.id=='apis':
                if f.value.attr+'.'+f.attr in docs:c['public_api']+=1
                else:c['unknown_api']+=1
            elif f.attr not in p.METHODS:
                if isinstance(f.value,ast.Name)and f.value.id=='apis':c['missing_app']+=1
                elif any(v.endswith('.'+f.attr)for v in docs):c['other_namespace']+=1
                elif f.attr in ('isoformat','replace','today','date','time','to_string','fromisoformat','duration','timedelta','in_timezone'):
                    c['calendar']+=1
                elif f.attr in ('findall','sub','match','split','dumps','loads','center','format_map'):
                    c['string']+=1
                else:c['other_method']+=1
    return dict(c)
def run():
    study=load(OUT/'first.json')
    docs=set(a.t.materials()[2])
    assert len(docs)==457
    table={};cache={}
    for job,trace in study['runs'].items():
        node=OUT/job;m,seed,arm=trace['args']
        if m not in cache:
            a.setup(m);cache[m]=a.l.c.get_tokenizer(m)
        tk=cache[m];scores=load(node/'scores.json')
        assert trace['grading']==sha(node/'scores.json')
        assert trace['check']==sha(node/'checked.json')
        for v in ('none','cue'):
            dest=node/(v+'.json.gz')
            assert sha(dest)==load(node/'checked.json')['digests'][dest.name]
            with gzip.open(dest,'rt')as f:raw=json.load(f)
            any_method=collections.Counter();problem=collections.Counter()
            identical=set();unusable=collections.Counter()
            for row,ids in zip(scores['report'][v]['rows'],raw,strict=True):
                text=a.t.parse(tk,ids)
                assert digest(text)==row['raw']
                res=summary(text,docs);any_method.update(res.keys())
                identical.add(row['raw'])
                if row['refusal']=='unsupported_method':problem.update(res.keys())
                if not row['success']and'public_api'not in res:unusable['no_recognized_call']+=1
                if ids[-1]!=tk.eos_token_id:unusable['at_cap']+=1
            label='/'.join((m,arm,v))
            table[label]=dict(represented=any_method,refused_method=problem,distinct=len(identical),other=unusable,n=len(raw))
            print(label,len(identical),dict(unusable),dict(problem),flush=True)
    files=[Path(__file__),Path(a.__file__),Path(p.__file__),OUT/'first.json']
    freeze(OUT/'format.json',dict(sources={f.name:sha(f)for f in files},table=table,job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':run()
