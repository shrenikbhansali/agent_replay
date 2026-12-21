"""Reconstruct a conditional LAPS schedule using only raw TRACE training rows."""
import sqlite3,random,math,collections,json,os,sys,subprocess,hashlib
from trace499 import Path,ROOT,sha,hx,SRC,HASH,TASKS,put,norm,zipfile,read,member
from catalogue699 import write
OUT=ROOT/'results/program/717'
DOC=ROOT/'notes/717_pre.md'
INV=ROOT/'results/program/499/inventory.json'
BASE=ROOT/'external/cl-code/Multimedia-Analytics-Laboratory--LAPS'
VERSION='3b41493fc5a7ac79c1f980dcdf7964a71a171dc0'
CODES={'scripts/prepare_replay_buffers.sh':'4f70f71f9cb38f92cccfc764558e5686ced224e4',
   'experiments/build_gold_replay_buffer.py':'ea7021788fab9887f29e22e061c778397ff10d58',
   'experiments/train_trace_simplex_stch_stage.py':'0b00b34794327f449bf145327fde5979cf36b1c6',
   'scripts/run_laps_full_stream.sh':'c0acfa4e45b05186820ab8ac28343a776ab35275'}
EPOCH=(5,3,7,5,3,5,5,7)
def pins():
    assert sha(SRC)==HASH
    # All four code blobs were inspected during the source review. Do not fetch in this audit.
    for name,key in CODES.items():
        doc=subprocess.check_output(['git','-C',str(BASE),'show',VERSION+':'+name],env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))
        assert hashlib.sha1(b'blob '+str(len(doc)).encode()+b'\0'+doc).hexdigest()==key
    return dict(code=sha(Path(__file__)),doc=sha(DOC),data=HASH,inventory=sha(INV),commit=VERSION,files=CODES)
def schedule():
    info=json.loads(INV.read_bytes())['versions']['5000']
    keys={};order={};phrases={}
    with zipfile.ZipFile(SRC)as z:
        for i,task in enumerate(TASKS):
            rows,dig=read(z,'5000',task)
            assert len(rows)==info[task]['rows']==5000 and dig==info[task]['sha256']
            seq=list(enumerate(rows));random.Random(42+1009*i).shuffle(seq)
            ref=list(range(len(rows)));random.Random(42+1009*i).shuffle(ref)
            assert [k for k,r in seq]==ref
            order[i]=[(i,k)for k,r in seq]
            for k,r in seq[:50]:
                keys[i,k]=hx([task,k,r['prompt'],r['answer']]);phrases[i,k]=hx(norm(r['prompt']))
    history=set();previous=set();ac=collections.Counter();bc=collections.Counter();rows=[];stages=[];sources=[]
    for stage in range(1,8):
        steps=math.ceil(5000/128)*EPOCH[stage]
        allocated,more=divmod(50,stage);buffer=[];streams=[]
        for i in range(stage):
            quota=allocated+int(i<more);pool=order[i][:quota]
            assert len(pool)==quota and (i==stage-1 or set(pool)<=previous)
            buffer.extend(pool)
            stream=[]
            for cycle in range(math.ceil(steps/quota)):
                part=list(pool)
                random.Random(42+9176*i+104729*cycle).shuffle(part)
                stream.extend(part)
            stream=stream[:steps]
            count=collections.Counter(stream);nums=list(count.values())
            assert len(count)==quota and sum(nums)==steps and max(nums)-min(nums)<=1
            streams.append(stream)
            rows.append(dict(current=TASKS[stage],history=TASKS[i],capacity=quota,fresh=len(set(pool)-history),
                        raw_steps=steps,raw_low=min(nums),raw_high=max(nums),unique_text=len({phrases[k]for k in pool}),
                        stored=hx([keys[k]for k in pool]),stream=hx([keys[k]for k in stream])))
        seen=set(buffer)
        assert len(seen)==len(buffer)==50
        logical=sum((list(x)for x in zip(*streams,strict=True)),[])
        assert len(logical)==steps*stage and set(logical)==seen
        stages.append(dict(current=TASKS[stage],prior=stage,capacity=len(buffer),retained=len(seen&previous),fresh=len(seen-history),
                         cumulative=len(history|seen),epochs=EPOCH[stage],raw_steps=steps,raw_draws=len(logical),
                         raw_min=min(collections.Counter(logical).values()),raw_max=max(collections.Counter(logical).values()),
                         normalized=len({phrases[k]for k in seen}),buffer=hx([keys[k]for k in buffer]),schedule=hx([keys[k]for k in logical])))
        ac.update(logical);bc.update(buffer)
        previous=seen;history.update(seen)
    assert history==set(ac)==set(bc)
    for i,task in enumerate(TASKS):
        subset=[k for k in history if k[0]==i]
        counts=[ac[k]for k in subset]
        sources.append(dict(task=task,distinct=len(subset),retained=sum(bc[k]for k in subset),raw_draws=sum(counts),
             raw_min=min(counts,default=0),raw_max=max(counts,default=0)))
    return dict(stages=stages,tasks=sources,details=rows),dict(distinct=len(history),appearances=sum(bc.values()),draws=sum(ac.values()),prompts=len({phrases[k]for k in history}))
def main():
    lock=pins();tables,receipt=schedule()
    assert (tables,receipt)==schedule()
    print(receipt,flush=True)
    OUT.mkdir(exist_ok=False,parents=True)
    h={k:write(OUT/(k+'.csv'),v)for k,v in tables.items()}
    print('verified',put(OUT/'verified.json',dict(job=os.environ['SLURM_JOB_ID'],pins=lock,checks=receipt,results=h)))
if __name__=='__main__':os.umask(0o077);main()
