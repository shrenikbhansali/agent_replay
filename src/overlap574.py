"""Compare public TRAINING members of two SuperNI packages. No evaluation or generation data."""
import sqlite3,ast,sys,os,collections,json
import check501 as fe
from check501 import ROOT,Path,sha,hx,put
A=ROOT/'external/cl-code/circle-hit--SAPT'
OUT=ROOT/'results/program/574'
def groups(p):
    code=ast.parse(p.read_text())
    nodes=[st for st in code.body if isinstance(st,ast.If)and ast.unparse(st.test)=='order_idx == 1']
    assert len(nodes)==1
    out=[]
    for stmts in (nodes[0].body,nodes[0].orelse):
        [v]=[st.value for st in stmts if isinstance(st,ast.Assign) and any(getattr(k,'id','')=='all_tasks'for k in st.targets)]
        ids=ast.literal_eval(v)
        assert len(ids)==len(set(ids))==15 and all(isinstance(x,str)for x in ids)
        out.append(ids)
    assert set(out[0])==set(out[1])
    return out
def allowed(x):
    if isinstance(x,str):return [x]
    assert isinstance(x,list)and len(x)>0 and all(isinstance(v,str)for v in x)
    return x
def main():
    files=[A/f'gen_script_superni_{n}.py'for n in ('t5','llama')]
    pair=groups(files[0]);assert pair==groups(files[1])
    names={v.split('_')[0]:v for v in pair[0]}
    orders=dict(SAPT=[[v.split('_')[0]for v in row]for row in pair],FOREVER=[fe.order(x)for x in (7,8)])
    assert all(set(x)==set(names)for a in orders.values()for x in a)
    print('orders',orders['SAPT']==orders['FOREVER'])
    tables={};counts=collections.Counter()
    for t in sorted(names):
        source=A/'CL_Benchmark'/'SuperNI'/names[t]/'train.json'
        packets=json.loads(source.read_text());arr=packets['Instances']
        rows=fe.read(t)
        sg={v['id']:v for v in arr};fg={v['id']:v for v in rows}
        ids=set(sg)&set(fg)
        repeated=lambda rows:sum(n-1 for n in collections.Counter(hx(r['input'])for r in rows).values())
        z=dict(sapt=len(arr),forever=len(rows),sapt_unique=len(sg),forever_unique=len(fg),ids=len(ids),
                sapt_repeat=repeated(arr),forever_repeat=repeated(rows),
                shared_inputs=len({x['input']for x in arr}&{x['input']for x in rows}),
                paired_inputs=sum(sg[k]['input']==fg[k]['input']for k in ids),
                paired_answers=sum(fg[k]['output']in allowed(sg[k]['output'])for k in ids),
                paired_records=sum(sg[k]['input']==fg[k]['input']and fg[k]['output']in allowed(sg[k]['output'])for k in ids),
                paired_definitions=sum(fg[k]['instruction']in packets['Definition']for k in ids),
                same_position=sum(y['id']==x['id']for x,y in zip(rows,arr)))
        counts.update(z)
        types={type(r['output']).__name__ for r in arr}
        assert len(types)==1
        if 'str'in types:
            change=collections.Counter((sg[k]['output'],fg[k]['output'])for k in ids)
            z['mapping']=[dict(sapt=u,forever=v,n=n)for(u,v),n in sorted(change.items())]
        else:assert z['paired_records']==len(ids)
        tables[t]=dict(z,source=sha(source),reference=sha(fe.data(t)),mode=next(iter(types)))
        print(t,z['sapt'],z['forever'],z['ids'],z['paired_records'],z['paired_definitions'])
    files.extend([Path(__file__),Path(fe.__file__),fe.BASE/'utils/dataset_order.py'])
    print('summary',dict(counts))
    print('done',put(OUT/'exact.json',dict(orders=orders,tasks=tables,totals=counts,job=os.environ['SLURM_JOB_ID'],
                      files={str(x.resolve().relative_to(ROOT)):sha(x)for x in files})))
if __name__=='__main__':
    os.umask(0o077);main()
