"""Read public DolphinBench metadata with a safe YAML loader. Do not run any third-party code."""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,csv,re,unicodedata,yaml
from cl_delta import ROOT,sha
from cl_delta_report import DEST,save
SOURCE=ROOT/'external/cl-code/mem0ai--dolphinbench'
PIN='81cb6f8405b40a9e76089cef650806a80af06ea2'
META=json.loads(SOURCE.with_suffix('.json').read_text())
assert META['commit']==PIN
OUT=DEST/'dolphin_screen'
NAMES=['morgan','alex','riley']
def read(path):
    s=(SOURCE/path).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(s)).encode()+b'\0'+s).hexdigest()==META['materialized'][path]
    if path.endswith('.json'):return json.loads(s)
    return yaml.load(s,Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader))
def norm(x):return ' '+re.sub(r'[^a-z0-9]+',' ',unicodedata.normalize('NFKC',str(x)).casefold()).strip()+' '
def panel(person):
    f='registry/personas/'+person+'/'
    reg=read(f+'facts.yaml')['facts']
    texts=read(f+'life_sim.yaml')['sessions']
    facts={r['id']:r for r in reg}
    messages={r['id']:'\n'.join(r['messages'])for r in texts}
    assert len(facts)==len(reg)and len(messages)==len(texts)
    return facts,messages
def tests(person):
    pref=f'tests/{person}/'
    return [read(path)for path in sorted(META['materialized'])if path.startswith(pref)and path.endswith('.yaml')]
def flatten(x):
    if isinstance(x,list):
        for a in x:yield from flatten(a)
    elif type(x)==str:yield x
def census():
    records=[];cases=[];summary={}
    for person in NAMES:
        facts,messages=panel(person)
        alltext=norm('\n'.join(messages.values()))
        schedule=tests(person)
        assert len(schedule)==200
        app=f'tests/{person}/state.json'
        raw=read(app)if app in META['materialized']else {}
        directory=defaultdict(set)
        for kind,key,path in [('slack_dm_log','user','result.user'),('slack_log','channel','result.channel'),
                    ('sms_log','to','result.to'),('sent_emails','to','result.to'),('inbox','from','result.to'),
                    ('calendar','attendees','result.to')]:
            vals={norm(a)for it in raw.get(kind,[])for a in flatten(it.get(key))}
            directory[path]|=vals
        print(person,len(facts),'facts',len(messages),'sessions',{k:len(v)for k,v in directory.items()},flush=True)
        data=[];support=set();touched=set()
        for ex in schedule:
            q=ex['test']
            anchors=ex['load_bearing_facts']
            assert all(k in facts for k in anchors)
            ids={j for k in anchors for j in facts[k]['source_session_ids']}
            support|=ids;touched.update(anchors)
            transcript=norm('\n'.join(messages[t]for t in sorted(ids)))
            critical=norm('\n'.join(facts[k]['statement']for k in anchors))
            rules=ex['grade']['config']['assertions']
            eligible=False;one=False;direct=False;deterministic=True
            for item in rules:
                if 'llm'in item['type']:deterministic=False
                if item['type']!='field_equals':continue
                path=item['path']
                for value in flatten(item['value']):
                    key=norm(value)
                    if len(key)<4:continue
                    literal=key in norm(q)
                    exact=key in transcript
                    empirical=key in alltext
                    unique=key in directory[path]
                    valid=exact and not literal
                    one|=valid
                    direct|=(not literal)
                    eligible|=valid and unique and len(directory[path])>=3
                    data.append(dict(person=person,case=ex['id'],tool=item.get('tool','-'),path=path,
                                 in_prompt=int(literal),in_sources=int(exact),in_history=int(empirical),
                                 in_evidence=int(key in critical),public=int(unique),registry_size=len(directory[path]),
                                 eligible=int(valid and unique and len(directory[path])>=3)))
            cases.append(dict(person=person,case=ex['id'],facts=len(anchors),sessions=len(ids),
                              named=int(one),hidden=int(direct),eligible=int(eligible),mechanical=int(deterministic),
                              tools=len(ex['expected_tool_calls']),words=len(q.split())))
        records.extend(data)
        block=[c for c in cases if c['person']==person]
        agg={t:sum(c[t]for c in block)for t in ('named','hidden','eligible','mechanical')}
        agg.update(anchors=len(touched),sources=len(support),history=len(messages),entries=len(facts),
                   grounded=sum(x['sessions']>0 for x in block),one_source=sum(x['sessions']==1 for x in block))
        summary[person]=agg
        print('verified',person,agg,flush=True)
    for f,z in [('checks',records),('cases',cases)]:save(OUT/(f+'.csv'),z)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    print(Counter((r['tool'],r['path'])for r in records if r['in_sources']and not r['in_prompt']).most_common(12))
    print('passed',len(cases),len(records),sha(OUT/'cases.csv'))
if __name__=='__main__':census()
