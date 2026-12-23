"""Aggregate only the public train solution formats and public interface of AppWorld."""
import collections,ast,re,json,os,statistics
import apps1155 as a
from pathlib import Path
ROOT=a.root
OUT=ROOT/'results/program/1176'
PLAN=ROOT/'notes/1176_pre.md'
def summary(xs):
    if not xs:return {}
    return dict(min=min(xs),median=statistics.median(xs),mean=statistics.mean(xs),max=max(xs))
def run():
    train=a.setup()['train']
    from appworld import AppWorld
    assert len(train)==90
    terms=collections.Counter();nodes=collections.Counter();qty=collections.defaultdict(list)
    variables=collections.Counter();apis={};prefix=collections.Counter();docs=[];argument_tags=collections.Counter()
    for tid in train:
        with AppWorld(task_id=tid,experiment_name='inventory1176',ground_truth_mode='full')as env:
            t=env.task;ref=t.ground_truth
            body=ref.compiled_solution_code_body
            tree=ast.parse(body)
            qty['chars'].append(len(body));qty['lines'].append(len(body.splitlines()))
            qty['user_chars'].append(len(t.instruction));things=list(ast.walk(tree))
            nodes.update(set(type(node).__name__ for node in things))
            direct=[x for x in ast.walk(tree) if isinstance(x,ast.Call)]
            names=[ast.unparse(x.func)for x in direct]
            qty['calls'].append(len(direct));qty['public_api_calls'].append(sum(v.startswith('apis.')for v in names))
            keys=set(ref.required_apis);apis[tid]=keys
            qty['distinct_endpoints'].append(len(keys))
            verbs=collections.Counter(n.split('.')[0]for n in keys)
            terms.update(verbs.keys())
            for n in names:
                if not n.startswith('apis.'):
                    variables[n if n in ('int','str','float','list','set','sorted','min','max','print','sum','round','len','range','next','enumerate','any','all','dict')else 'other']+=1
            for v in direct:
                if not ast.unparse(v.func).startswith('apis.'):continue
                for p in v.keywords:argument_tags[type(p.value).__name__]+=1
            docs.append(sum(len(d)for d in t.api_docs.values()))
            for z in tree.body[:1]:prefix[type(z).__name__]+=1
    coverage=[]
    for k,v in apis.items():
        others=set().union(*(r for m,r in apis.items()if k.partition('_')[0]!=m.partition('_')[0]))
        coverage.append(len(v&others)/max(1,len(v)))
    job=os.environ['SLURM_JOB_ID'];path=OUT/job;path.mkdir(parents=True)
    rec=dict(n=len(apis),scenarios=len({t.split('_')[0]for t in train}),job=job,statistics={k:summary(v)for k,v in qty.items()},
             solution_apps=terms,formats=nodes,first=prefix,parameter_formats=argument_tags,other_calls=variables,
             documented=summary(docs),across_scenario_coverage=summary(coverage),
             distinct=len(set().union(*apis.values())),version=a.md.version('appworld'),
             sources={str(f.relative_to(ROOT)):a.digest(f)for f in (Path(__file__),Path(a.__file__),PLAN,ROOT/'jobs/apps1176.sh',a.base/'SHA256SUMS')})
    print(json.dumps(rec))
    with (path/'checked.json').open('x')as f:json.dump(rec,f,indent=2)
if __name__=='__main__':run()
