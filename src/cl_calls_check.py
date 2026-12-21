"""Read the serialized streams in isolation, reject unintended tool calls, and verify blind splits."""
from cl_calls import *
from cl_tool_screen import INVENTORY,norm
from collections import defaultdict,Counter
import re
def check(s):
    ref=plan(s)
    assert ref['source']==sha(INVENTORY)
    spec=fetch(s,'schema');people=fetch(s,'people');labels=fetch(s,'truth')
    names={k:{u:j for j,u in enumerate(a)}for k,a in people.items()}
    assert len(set.union(*(set(t)for t in names.values())))==60
    assert set(spec)==set(BASE+OTHER)
    for a in BASE:
        assert spec[a]['fields']==loads(INVENTORY)['schema'][a]['fields']
    def symbols(keys):
        return {k for a in keys for k in [a,*spec[a]['fields'],*(v for t in spec[a]['options']for v in t)]}
    assert not symbols(BASE)&symbols(OTHER)
    old=labels['initial']
    assert sorted(map(fp,old[0]))==sorted(map(fp,old[1]))==sorted(map(fp,loads(INVENTORY)['profiles']))
    vocab={};used=set()
    for name,unit,tag in [('initial0','primary','first'),('initial1','primary','second'),
             ('steady','current','second'),('shuffle','current','second'),
             ('familiar','practice','third'),('permuted','practice','third'),
             ('fresh','practice','third'),('randomized','practice','third')]:
        rows=fetch(s,name)
        assert len(rows)==B*STEPS
        counts=Counter();lex=set();ids=set()
        for i in range(0,len(rows),B):
            pair=rows[i:i+B]
            ids_here=set();customer=set();batch=set()
            controls=[]
            for prompt,response in pair:
                head,u,x,key,o,z=prompt.splitlines()
                assert z=='Call:' and key.startswith('Selected ')and o.startswith('Overrides: ')
                user=u.removeprefix('Customer: ');num=names[unit][user]
                customer.add(user)
                query=x.removeprefix('Request: ')
                lex.add(norm(query));sample,ticket=key.removeprefix('Selected ').split(': ')
                assert ticket.isdecimal() and len(ticket)==6
                ids_here.add(ticket)
                force=json.loads(o.removeprefix('Overrides: '))
                answer=json.loads(response);service=answer['name'];args=answer['arguments']
                batch.add(service)
                fields=spec[service]['fields']
                assert service in (OTHER if name in NEW else BASE)
                assert sample==fields[0] and set(force)<=set(fields[1:])
                q=dict(key=sample,item=ticket,tool=service,text=query,override=force)
                assert prompt==make_prompt(q,user) and execute(q,spec,response)==answer
                assert all(args[k]==v for k,v in force.items())
                counts[service,bool(force)]+=1
                if name not in ('permuted','randomized','shuffle'):
                    profile=old[int(name[-1])][num]if name.startswith('initial')else labels[tag][num]
                    desired={sample:ticket,**dict(zip(fields[1:],profile[service])),**force}
                    assert desired==args
            assert len(ids_here)==len(batch)==1 and len(customer)==B
            assert not ids_here&ids
            ids.update(ids_here)
        assert len(counts)==8 and all(v==(40 if k[1]else 120)*B for k,v in counts.items())
        vocab[name]=(lex,ids)
    for k in ('initial0','steady','familiar','fresh'):
        u,v=vocab[k]
        assert not used&u;used.update(u)
        for l in ('initial0','steady','familiar'):
            if k!=l and (k,l)!=('fresh','familiar'): assert not v&vocab[l][1]
    lex=set()
    for data in ['test','probes']:
        partition=set()
        for q in fetch(s,data):
            kind=q['cohort']
            origin='primary'if kind=='probe'else 'practice'if kind in ('fresh','familiar')else kind
            code=q['item']
            assert names[origin][q['name']]==q['user']
            assert all(code not in table[1]for table in vocab.values())
            partition.add(norm(q['text']))
            assert norm(q['text'])not in used
            if kind=='probe':
                assert not q['override']
                assert len(set(candidates(q,spec)))==len(candidates(q,spec))
                continue
            if kind!='primary':continue
            k=q['tool'];u=q['user']
            a,b=[call(q,spec,h[u][k])for h in old]
            assert (q['kind']!='implicit'or a!=b)and (q['kind']!='explicit'or a==b)
            assert execute(q,spec,compact(a))==a and execute(q,spec,compact(b))==b
            first=spec[k]['fields'][1]
            changes=[{},dict(a,name='x'),dict(a,arguments={}),dict(a,arguments={**a['arguments'],first:'illegal'}),
                     dict(a,arguments={**a['arguments'],q['key']:'1'}),dict(a,arguments={**a['arguments'],'extra':True})]
            for bad in changes:assert execute(q,spec,compact(bad))is None
            for bad in ['{"name":"bad",'+compact(a)[1:],'null',compact(a)[:-1],compact(a)+'.']:
                assert execute(q,spec,bad)is None
        assert not partition&lex;lex.update(partition)
    print('independent syntax, metadata, profiles, partitions, schema and stream checks passed',s,flush=True)
if __name__=='__main__':
    for seed in SEEDS:check(seed)
