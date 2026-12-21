"""Integrity and split metadata only. Private role instructions are separated from the roster."""
from pathlib import Path
from collections import Counter,defaultdict
from world465 import ROOT,sha,write,read
import ast,hashlib,json,os,subprocess,sys
REPO=ROOT/'external/cl-code/sierra-research--tau-bench'
REV='59a200c6d575d595120f1cb70fea53cef0632f6b'
SRC=REPO/'tau_bench/envs/retail'
TRAIN=SRC/'tasks_train.py'
OUT=ROOT/'results/program/488';DOC=OUT/'roster.json';PRIVATE=OUT/'private/users.json'
def key(s):return hashlib.sha256(('488|'+s).encode()).hexdigest()
def paths():
    return [TRAIN,SRC/'wiki.md',SRC/'wiki.py',SRC/'env.py',SRC.parent/'base.py',SRC.parent/'tool.py',REPO/'LICENSE']+[
      SRC/'data'/(t+'.json')for t in ('orders','users','products')]+sorted((SRC/'tools').glob('[a-z]*.py'))
def integrity():
    ps=paths();rel=[str(q.relative_to(REPO))for q in ps]
    cmd=['git','-C',str(REPO)]
    assert subprocess.check_output(cmd+['rev-parse','HEAD']).decode().strip()==REV
    record=subprocess.check_output(cmd+['ls-tree','-r',REV,'--']+rel).decode().splitlines()
    table={s.split('\t')[1]:s.split('\t')[0].split()[2]for s in record}
    assert len(table)==len(ps)
    for name,file in zip(rel,ps):
        raw=file.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==table[name],name
    return {name:sha(q)for name,q in zip(rel,ps)}
def stamps():
    return {p.name:sha(p)for p in (Path(__file__),ROOT/'notes/488_pre.md',ROOT/'notes/488_split.md')}
def calls():
    items=ast.parse(TRAIN.read_bytes())
    [x]=[q.value for q in items.body if isinstance(q,ast.Assign)and q.targets[0].id=='TASKS_TRAIN']
    assert isinstance(x,ast.List) and len(x.elts)==500
    for node in x.elts:
        assert isinstance(node,ast.Call)and node.func.id=='Task'and not node.args
        yield {p.arg:p.value for p in node.keywords}
def plan(users):
    p=list(range(len(users)))
    def find(i):
        while p[i]!=i:p[i]=p[p[i]];i=p[i]
        return i
    joined=[{},{}]
    for i,row in enumerate(users):
        for j,x in enumerate([row['user_id'].lower(),' '.join(row['instruction'].lower().split())]):
            assert x
            k=joined[j].setdefault(x,i)
            p[find(k)]=find(i)
    groups=defaultdict(list)
    for i in range(len(users)):groups[find(i)].append(i)
    panels={name:[]for name in ('pilot','development','reserved')};start=0;gs=Counter();split={}
    for members in sorted(groups.values(),key=lambda items:key('component|'+str(items))):
        name='pilot' if start<25 else ('development' if start<325 else 'reserved')
        panels[name].extend(members);start+=len(members);gs[name]+=1
        for i in members:split[i]=name
    assert start==500 and min(gs.values())>0
    for j,attr in enumerate(('user_id','instruction')):
        seen={}
        for i,r in enumerate(users):
            u=' '.join(r[attr].lower().split());assert seen.setdefault(u,split[i])==split[i]
    stats=dict(n=start,identifiers=len(joined[0]),scripts=len(joined[1]),components=len(groups),largest=max(map(len,groups.values())),
          group_counts=dict(gs),sizes={n:len(rows)for n,rows in panels.items()})
    return panels,stats
def uid(i):return key('task|'+str(i))
def roster():
    s=read(DOC);assert stamps()==s['inputs'];return s
def run():
    pin=integrity()
    users=[{k:ast.literal_eval(q[k])for k in ('user_id','instruction')}for q in calls()]
    panels,stats=plan(users)
    sizes=[len(x['instruction'])for x in users]
    print('audit',stats,'characters',min(sizes),round(sum(sizes)/len(sizes),1),max(sizes))
    allowed={n:[uid(i)for i in z]for n,z in panels.items()if n!='reserved'}
    private={uid(i):users[i]['instruction']for n,x in panels.items()if n!='reserved'for i in x}
    assert len(private)==sum(map(len,allowed.values()))
    print('receipt',write(DOC,dict(inputs=stamps(),source=pin,rev=REV,counts=stats,split=allowed,
        sealed=key(str(panels['reserved'])),simulator=write(PRIVATE,private))))
if __name__=='__main__':
    os.umask(0o077);run()
