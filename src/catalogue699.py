"""Descriptive order and novelty census for EvoHarnessBench tool adaptation rows."""
import os,json,csv,collections,hashlib,sys,re,math,itertools
from pathlib import Path
import obtain699 as src
from obtain699 import ROOT,BASE,PLAN
OUT=ROOT/'results/program/699'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hx(v):return hashlib.sha256(json.dumps(v,ensure_ascii=True,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def put(path,v):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('x')as f:json.dump(v,f,sort_keys=True,indent=1)
    return sha(path)
def write(p,rows):
    with p.open('x',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)
    return sha(p)
def normalized(q):return ' '.join(q.lower().split())
def lexical(q):return set(re.findall('[a-z0-9]+',q.lower()))
def common(a,b):
    u,v=lexical(a),lexical(b)
    return len(u&v)/math.sqrt(max(1,len(u)*len(v)))
def load(rel,domain,i):
    result=[]
    for line in rel.read_bytes().splitlines():
        row=json.loads(line)
        assert row['split']=='train'and row['domain']==domain and row['version']=='v'+str(i)
        q=row['user_prompt'];code=row['system_prompt']
        assert isinstance(q,str)and q.strip()and isinstance(code,str)
        target=row['oracle_tools'];menu=row['cummulative_tools']
        assert all(isinstance(k,str)and k.strip() for k in target+menu)
        result.append(dict(k=hx([domain,row['task_id']]),raw=hx(row['task_id']),domain=domain,stage=i,q=q,
                       context=code,target=target,menu=menu))
    return result
def matchrate(q,names):
    return sum(re.search(r'(?<![A-Za-z0-9_])'+re.escape(s)+r'(?![A-Za-z0-9_])',q,re.I)is not None for s in names)
def summary():
    prior={d:[]for d in PLAN}
    rows=[];history={};stages=[];receipts={}
    for d,i,n,k,rel,p,e in src.records():
        receipts[rel]=src.verify(p.read_bytes(),e)
        block=load(p,d,i)
        assert block
        earlier=prior[d]
        previous=set(earlier[-1]['menu'])if earlier else set()
        known=set(s for old in earlier for s in old['target'])
        gold={frozenset(z['target'])for z in earlier}
        canonical={frozenset(z['menu'])for z in block};ordered={tuple(z['menu'])for z in block}
        menu=set(block[0]['menu']);relevant=set()
        first=set();middle=set()
        for idx,z in enumerate(block):
            selected=set(z['target']);now=set(z['menu']);q=z['q'];h=z['context']
            relevant.update(selected)
            if selected&previous:first.add(idx)
            if selected-previous:middle.add(idx)
            recs=sorted(earlier,key=lambda r:(-common(q,r['q']),r['k']))
            neighbors=[set(y['target'])for y in recs[:3]]
            near=set.union(set(),*neighbors)
            eq=any(normalized(r['q'])==normalized(q)for r in earlier)
            rows.append(dict(domain=d,stage=i,id=z['k'],raw=z['raw'],request=hx(normalized(q)),system=hx(h),menu=hx(sorted(now)),printed=hx(z['menu']),
                  label=hx(sorted(selected)),length=len(selected),width=len(now),qchars=len(q),schars=len(h),
                  opening=int(i==1),empty=int(not selected),duplicate_target=len(z['target'])-len(selected),duplicate_menu=len(z['menu'])-len(now),
                  outside=len(selected-now),old=len(selected&previous),new=len(selected-previous),witnessed=len(selected&known),
                  heldback=len(selected&previous-known),mixed=int(bool(selected&previous)and bool(selected-previous)),
                  repeated=int(frozenset(selected)in gold),same=int(eq),user_literals=matchrate(q,selected),system_literals=matchrate(h,selected),
                  user_mentions=matchrate(q,now),system_mentions=matchrate(h,now),from_one=len(selected&neighbors[0])if neighbors else 0,
                  from_three=len(selected&near),can_copy=int(bool(selected)and selected<=near),from_first=int(z['menu'][0]in selected),
                  from_last=int(z['menu'][-1]in selected)))
        stages.append(dict(domain=d,stage=i,paper_n=n,n=len(block),paper_width=k,width=len(menu),orders=len(ordered),
                      sets=len(canonical),lost=len(previous-menu),added=len(menu-previous),observed=len(relevant-previous),
                      targets=len(relevant),mixed=len(first&middle),old_only=len(first-middle),new_only=len(middle-first),eligible=len(middle),
                      unique_labels=len(set(frozenset(z['target'])for z in block)),unique_requests=len(set(normalized(z['q'])for z in block))))
        earlier.extend(block)
    assert len(stages)==32
    return rows,stages,receipts
def cross(rows):
    out=[];joints=[]
    for d,e in itertools.combinations(PLAN,2):
        x=[v for v in rows if v['domain']==d];y=[v for v in rows if v['domain']==e]
        out.append(dict(d=d,e=e,**{k:len({v[k]for v in x}&{v[k]for v in y})for k in ['raw','request','label','menu','system']}))
    for domain in ['all',*PLAN]:
        for mode in ('all','first','later'):
            sel=[r for r in rows if(domain=='all'or domain==r['domain'])and(mode=='all'or (mode=='first')==bool(r['opening']))]
            if not sel:continue
            total={k:sum(r[k]for r in sel)for k in ('length','width','qchars','schars','empty','duplicate_target','duplicate_menu','outside',
                'old','new','witnessed','heldback','mixed','repeated','same','user_literals','system_literals','user_mentions','system_mentions',
                'from_one','from_three','can_copy','from_first','from_last')}
            other={k:len(set(r[k]for r in sel))for k in ('id','raw','request','label','menu','printed','system')}
            more={k:sum(int(r[k]>0)for r in sel)for k in ('old','new','witnessed','heldback','user_literals','system_literals')}
            joints.append(dict(domain=domain,mode=mode,n=len(sel),**total,**{'uni_'+k:v for k,v in other.items()},
                 **{'any_'+k:v for k,v in more.items()},max_width=max(r['width']for r in sel),max_target=max(r['length']for r in sel)))
    return out,joints
def main():
    rows,stages,receipts=summary();crossings,totals=cross(rows)
    OUT.mkdir(parents=True,exist_ok=False)
    files={k:write(OUT/(k+'.csv'),v)for k,v in dict(cases=rows,stages=stages,domains=crossings,counts=totals).items()}
    print(*totals[:3],sep='\n')
    print('checked',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],revision=src.REV,artifacts=files,sources=receipts,
         docs={str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__).resolve(),Path(src.__file__).resolve(),src.DOC,
                       BASE/'tools.json',BASE/'tree.json',BASE/'tools.md',BASE/'origin.json']})))
if __name__=='__main__':
    os.umask(0o077);main()

