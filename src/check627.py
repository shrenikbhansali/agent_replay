"""Independent scorer check and cross-stage reuse under four distinct definitions."""
import scale627 as audit
from toolace627 import *
def audit_public():
    root=ast.parse(EVAL.read_text())
    methods={v.name:v for v in root.body if isinstance(v,ast.FunctionDef)}
    assert {'parse_tool_string','compute_metrics'}<=set(methods)
    pattern,=[z.value.args[0].value for z in root.body if isinstance(z,ast.Assign)and getattr(z.targets[0],'id','')=='FUNC_PATTERN']
    pieces,=[u.args[0].value for u in ast.walk(methods['parse_tool_string'])if isinstance(u,ast.Call)and getattr(u.func,'attr','')=='split'and getattr(u.func.value,'id','')=='re']
    assert pattern==r'(\w+)\s*\((.*?)\)' and pieces==r',(?![^\(]*\))'
    def check(msg):
        pairs=[(name,s.strip().split('=',1)) for name,line in re.findall(pattern,msg,re.S)for s in re.split(pieces,line)if '='in s]
        groups={}
        for k,(arg,v)in pairs:groups.setdefault(k,{})[arg.strip()]=v.strip()
        assert groups==audit.baseline(msg)
        return groups
    return check
def state(rows):
    return {u: set().union(*(x[u]for x in rows))for u in ('short','public','name','exact','user','candidate','shown')}
def report(records):
    memory={k:set()for k in state([])}
    results=[]
    for block in records:
        ct=collections.Counter()
        def seen(k,v):return bool(memory[k]&v[k])
        for row in block:
            ct['n']+=1
            for k in memory:
                ct[k]+=int(seen(k,row))
                ct[k+'_all']+=int(bool(row[k])and row[k]<=memory[k])
            ct['false_seen']+=int(seen('public',row)and not seen('name',row))
            ct['false_new']+=int(not seen('public',row)and seen('name',row))
            ct['short_seen']+=int(seen('short',row)and not seen('name',row))
            ct['first_repeat']+=int(row['first']in memory['name'])
            ct['before_any_target']+=int(bool(row['exact']&memory['shown']))
            ct['old_in_menu']+=int(bool(row['shown']&memory['exact']))
            ct['with_repeat_literals']+=int(seen('name',row)and seen('user',row))
            ct['mixed']+=int(seen('exact',row)and not row['exact']<=memory['exact'])
        results.append(dict(ct))
        for k,v in state(block).items():memory[k].update(v)
    return results
def run():
    sig=audit.files();verified=read(audit.RESULT)
    assert verified['pins']==sig
    public=audit_public()
    cases=[];facts=[];cross=collections.Counter();suffix=collections.defaultdict(set)
    for group in records():
        stage=[];pairs=[]
        for entry in group:
            row,c=audit.classify(entry);pairs.append(row)
            raw=entry['x']['conversations'][1]['value']
            officials=public(raw)
            assert set(officials)==set(row['legacy'])
            specs=audit.names_from_system(entry['x']['system'])
            listed=[v['name']for v in specs]
            calls=audit.parsed(raw.strip(),listed)
            if not calls:continue
            assert len(calls)==len(row['spec'])and [n for n,p in calls]==row['correct']
            # A second witness for every recovered identifier at the start of a call.
            assert all(re.search(r'(?:\[|,)\s*'+re.escape(k)+r'\s*\(',raw)for k,v in calls)
            assert all(any(n['name']==k and hx(n)==w for n in specs)for (k,_),w in zip(calls,row['spec']))
            def last(n):
                tok=re.findall(r'\w+',n)
                return tok[-1]if tok else n
            for n,p in calls:suffix[last(n)].add(n)
            stage.append(dict(i=entry['i'],name=set(row['correct']),exact=set(row['spec']),first=row['correct'][0],
                        short=set(last(k)for k in row['correct']),public=set(officials),user={row['q']},
                        candidate=set(row['candidates']),shown=set(row['interface'])))
            cross['incomplete']+=int(any(k not in officials for k,p in calls))
            cross['new_name']+=int(bool(set(officials)-set(row['correct'])))
            cross['extra_or_missing']+=int(set(officials)!=set(row['correct']))
            cross['repeated']+=int(c['repeat'])
            cross['zero_calls']+=int(not officials)
            cross['spec_matches']+=c['sys_match']
        cases.append(stage);facts.append(pairs)
    assert hx(facts)==verified['rows']
    hits=report(cases)
    assert sum(z['n']for z in hits)==verified['total']['strict']
    collapsed=dict(groups=len(suffix),collisions=sum(len(t)>1 for t in suffix.values()),names=sum(len(t)for t in suffix.values()if len(t)>1),
                   top=sorted([[len(v),k] for k,v in suffix.items()],reverse=True)[:10])
    print('cross',dict(cross),collapsed,flush=True)
    for x in hits:print('per stage',*[k+'='+str(x[k])for k in ('n','short','public','name','exact','false_seen','false_new','before_any_target','old_in_menu','user','mixed')])
    orders=[]
    for seq in itertools.permutations(range(4)):
        scores=report([cases[k]for k in seq])
        orders.append(dict(order=list(seq),all={k:sum(a[k]for a in scores[1:])for k in scores[0]}))
    assert all(q['all']['public']>q['all']['name']for q in orders)
    print('totals',orders[0],flush=True)
    print('checked',put(OUT/'cross.json',dict(job=os.environ['SLURM_JOB_ID'],code=sha(Path(__file__)),source=sha(audit.RESULT),
            scores=hits,overlap=dict(cross),aliases=collapsed,orders=orders)))
if __name__=='__main__':
    os.umask(0o077);run()
