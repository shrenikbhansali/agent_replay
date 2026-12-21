"""Repeat the exact ScienceWorld fixtures in four fresh JVMs running the specified local source build."""
import sqlite3
from build523 import ROOT,Path,DEST,JAR,SUPPORT,sources,PLAN,SRC,API,os,json,sha,hx,put,time
from diagnose505 import grade,a,base,tempfile,unpack
import shutil,sys
FLOW=a.OUT/'science.json'
OLD=a.OUT/'diagnosis.json'
PROOF=DEST/'same.json'
def links():
    return {str(p.relative_to(ROOT)):sha(p)for p in [Path(__file__),ROOT/'src/diagnose505.py',ROOT/'src/build523.py',
                      ROOT/'src/reserve502.py',FLOW,OLD,SUPPORT,base.OUT/'science.json']}
def load(p):return json.loads(p.read_text())
def setup(loc):
    receipt=load(SUPPORT);assert receipt['pins']==sources()and receipt['jar']==sha(JAR)
    assert 'scienceworld'not in sys.modules
    unpack(loc)
    local=Path(loc)/'dev-source'
    pkg=local/'scienceworld';pkg.mkdir(parents=True,exist_ok=False)
    for p in API:shutil.copyfile(SRC/'scienceworld'/p,pkg/p)
    shutil.copyfile(JAR,pkg/'scienceworld.jar')
    (pkg/'version.py').write_text("__version__='1.3.0+e8216d6'\n")
    sys.path.insert(0,str(local))
    import scienceworld
    assert scienceworld.__version__=='1.3.0+e8216d6'and pkg==Path(scienceworld.__file__).parent
    return scienceworld.ScienceWorldEnv
def combine(doc):
    scores=grade(doc)
    return {k:sum((all(row[k])if isinstance(row[k],list)else row[k])for row in scores.values())
       for k in next(iter(scores.values()))}
def go():
    start=time.monotonic()
    g=a.pilot();previous=load(OLD);index=load(FLOW)['items']
    known=load(base.OUT/'science.json')['variations']
    assert len(index)==len(known)==16 and previous['pins']==a.pins()
    allruns=[];split={};covered={}
    with tempfile.TemporaryDirectory()as loc:
        Env=setup(loc)
        for j in range(4):
            w=Env(envStepLimit=30);trial={}
            try:
                assert not w.goldPathGenerated
                for q in index[::1 if j<2 else -1]:
                    t=q['t'];v=q['v']
                    b=a.quick(w,t,v,g);assert not w.goldPathGenerated
                    trial[t]=dict(v=v,goal=b['goal'],obs=[b['initial']]+[x[1]for x in b['trace']],scores=[x[2:]for x in b['trace']])
                    partition={z:list(getattr(w,'get_variations_'+z)())for z in ('train','dev','test')}
                    assert v in partition['train']
                    if not j:
                        split[t]={z:sorted(x)==sorted(known[t][z])for z,x in partition.items()}
                        covered[t]=partition
                    else:assert covered[t]==partition
            finally:w.close()
            allruns.append(trial)
            print(j,len(trial),round(time.monotonic()-start,2),flush=True)
    totals=combine(allruns)
    between=[combine([prev,allruns[j]])for j,prev in enumerate(previous['data'])]
    print('within',totals,'across',between[0],'changed partition',sum(not all(x.values())for x in split.values()))
    print(put(PROOF,dict(pins=links(),new=allruns,totals=totals,details=grade(allruns),prior=previous['totals'],between=between,
             split=split,job=os.environ['SLURM_JOB_ID'],wall=time.monotonic()-start)))
if __name__=='__main__':
    os.umask(0o077);go()
