"""Extract locked model inputs and reference labels to separate files."""
from migration import *
import stats_io as io
import reserve
sys.path.insert(0,str(ROOT/'.parquet'))
import pyarrow.parquet as pq


def one(t,row):
    if t==0:
        q=row['question'].strip()
        opt=[s.strip() for s in row['choices']]
        y=int(row['answer'])
        assert len(opt)==4 and 0<=y<4
        return q,opt,str(y),row['subject']
    if t==1:
        q=row['question'].strip()
        opt=[s.strip() for s in row['options']]
        y=int(row['answer_index'])
        assert 0<=y<len(opt) and LETTERS[y]==row['answer'].strip()
        return q,opt,str(y),row['category']
    if t==2:
        answer,marked=last_num(row['answer'])
        assert answer and marked
        tail=row['answer'].rsplit('####',1)[1].strip().replace(',','')
        assert good(answer,tail)
        return row['question'].strip(),[],answer,'gsm8k'
    if t==3:
        q=row['Body'].strip()+' '+row['Question'].strip()
        a=row['Answer'].strip()
        assert good(a,a)
        return q,[],a,row['Type']
    raise ValueError


def build():
    protocol()
    BASE.mkdir(exist_ok=True,parents=True)
    (io.RES/'migration').mkdir(exist_ok=True)
    tasks=[];seen=set();proc=[]
    for tid,name in enumerate(TASKS):
        root=folder(tid)
        root.mkdir(exist_ok=True)
        n=SIZES[tid]
        p=ROOT/'env'/('qa_'+name+'.json')
        spec=load(p)
        file,=[fn for fn in spec['files'] if fn.endswith('.parquet')]
        src=ROOT/'external/qa'/name/file
        assert digest(src)==spec['files'][file]['sha256']
        tab=pq.ParquetFile(src)
        assert tab.metadata.num_rows==n
        keys=[];code=[];opts=[];groups=[];start=[]
        for chunk in tab.iter_batches(batch_size=512):
            for row in chunk.to_pylist():
                question,options,label,group=one(tid,row)
                assert question.strip()
                marker=hashlib.sha256(' '.join(question.split()).encode()).hexdigest()
                keys.append(label);code.append(marker);opts.append(len(options));groups.append(group)
                start.append(prompt(question,options))
        issue=root/'prompts.jsonl.gz'
        with gzip.open(issue,'xt',encoding='utf-8') as f:
            for i,(v,num) in enumerate(zip(start,opts)):f.write(json.dumps([i,num,v],ensure_ascii=False)+'\n')
        match=sum(k in seen for k in code)
        seen.update(code)
        key=root/'keys.npz'
        with key.open('xb') as f:np.savez(f,y=np.array(keys),code=np.array(code),group=np.array(groups))
        seq=root/'schedule.npz'
        with seq.open('xb') as f:np.savez(f,order=order(tid),counts=reserve.table(n,WEIGHT))
        info=dict(name=name,task=tid,n=n,source=digest(p),prompts=digest(issue),keys=digest(key),
                  schedule=digest(seq),dup=n-len(set(code)),earlier=match,minopt=min(opts),maxopt=max(opts),
                  groups=len(set(groups)),same_prompt=n-len(set(start)),minlen=min(map(len,start)),maxlen=max(map(len,start)))
        tasks.append(info);print(info)
    io.write('migration/input.csv',tasks)
    print(stamp(BASE/'input.json',dict(plan=digest(PLAN),tasks=tasks,source=digest(__file__),seed=SEED)))


if __name__=='__main__':build()
