"""Expose original training messages only. Keep source answers, goals and system state separate."""
from catalog495 import ROOT,OUT,DOC,SETS,public,sha,read,write,hashed,rows,load,Path,os,Counter
from contextbank import records,DATA
from refresh import normalize
from collections import defaultdict
import re
PUBLIC=OUT/'messages.json';GUARD=OUT/'private/roles.json'
def sources():return {p.name:sha(p)for p in [Path(__file__),DOC,ROOT/'src/catalog495.py',DATA,ROOT/'src/refresh.py']}
def visible():
    d=read(PUBLIC);assert d['sources']==sources()
    return d
def ids(k,i):return hashed(f'495|turn|{k}|{i}')
def run():
    assert not PUBLIC.exists()and not GUARD.exists()
    cat=load();v=public();w=v['work'];bank=set(u for u,t,y in records('D'))
    past=set((a['db'],normalize(a['q']))for a in w.values())
    trained=set((w[u]['db'],normalize(w[u]['q']))for u in bank)
    assert trained<=past
    turns={};role={};summary={}
    for k in SETS:
        stats=Counter();grouped=defaultdict(set);final_fields=Counter()
        for i,r in rows(k,cat['keep']):
            db=r['database_id'];uid=ids(k,i);t=r['interaction'];stats['dialogues']+=1
            assert uid not in turns
            if not t:stats['empty']+=1;continue
            goal=r['final'];final_fields.update(goal.keys())
            key=(db,normalize(goal.get('utterance','')))
            role[uid]=dict(source=k,i=i,final_in_spider=int(key in past),final_in_practice=int(key in trained))
            stats['goal_same_spider']+=int(key in past);stats['goal_same_practice']+=int(key in trained)
            messages=[]
            for j,x in enumerate(t):
                s=x['utterance'];assert isinstance(s,str)
                q=normalize(s)
                messages.append(s)
                stats['turns']+=1;stats['empty_string']+=int(not q)
                stats['chars_max']=max(stats['chars_max'],len(s))
                stats['lines']+=int('\n'in s);stats['sql_like']+=int(bool(re.search(r'(?i)\bselect\b.{0,80}\bfrom\b',s)))
                stats['pipe']+=int('|'in s);stats['prompt_marker']+=int('SQL:'in s)
                if j:
                    stats['follow']+=1;stats['same_spider']+=int((db,q)in past);stats['same_practice']+=int((db,q)in trained)
                    stats['short']+=int(1<=len(q.split())<=5);grouped[db,q].add(uid)
            turns[uid]=dict(corpus=k,db=db,prior=cat['keep'][db],messages=messages)
        stats['ambiguous_groups']=sum(len(g)>1 for g in grouped.values())
        stats['ambiguous_cases']=sum(len(g)for g in grouped.values()if len(g)>1)
        assert stats['dialogues']==cat['report'][k]['eligible']
        summary[k]=dict(stats=stats,final_fields=final_fields)
        print(k,summary[k],flush=True)
    key=write(GUARD,dict(inputs=sources(),roles=role))
    print(write(PUBLIC,dict(sources=sources(),turns=turns,aggregate=summary,private=key)))
if __name__=='__main__':
    os.umask(0o077);run()
