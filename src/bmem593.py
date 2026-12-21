"""Compare a published training list to our enrollment by exact path, without reading any game."""
from pathlib import Path
import collections,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT/'external/cl-code/kms0805--B-Mem'
FILES=[REPO/'bmem/games/alfworld_train200.txt',ROOT/'results/program/518/split.json',ROOT/'results/program/547/enrollment.json',
       REPO/'README.md',REPO/'scripts/eval_alfworld.sh',REPO/'scripts/train_sft.sh',Path(__file__)]
def sha(k):return hashlib.sha256(k.read_bytes()).hexdigest()
def run():
    K,A,B,*_=FILES
    ids=K.read_text().splitlines();S=set(ids);assert len(ids)==len(S)==200
    assert all(k.startswith('json_2.1.1/train/')and k.endswith('/game.tw-pddl')for k in S)
    a=json.loads(A.read_text());p=a['groups']
    b=json.loads(B.read_text())['groups']['home']
    early=set(sum(b['I'],[]))
    assert early==set(sum(b['B'],[]))==set(sum(b['R'],[]))
    groups={k:set(q)for k,q in p.items()if k!='development'}
    groups.update(excluded=set(a['excluded']),stream=early,ongoing_probe=set(b['probe']),
                  unused_development=set(p['development'])-set(b['probe'])-early)
    allkeys=set.union(*groups.values())
    assert S<=allkeys and sum(map(len,groups.values()))==len(allkeys)==3553
    main={k:len(q&S)for k,q in groups.items()}
    families=collections.Counter(k.split('/')[2].split('-')[0]for k in S)
    room=lambda q:{int(k.split('/')[2].split('-')[-1])for k in q}
    doc=dict(commit='93b8d1ab6c0f6f130e46901183232332e108575f',files={str(k.resolve().relative_to(ROOT)):sha(k)for k in FILES},
             n=len(S),families=families,rooms=len(room(S)),matches=main,
             matched_rooms={k:len(room(q)&room(S))for k,q in groups.items()})
    print(main,doc['matched_rooms'],families,doc['rooms'])
    out=ROOT/'results/program/593/bmem.json';out.parent.mkdir(exist_ok=True,parents=True)
    if out.exists():assert json.loads(out.read_text())==doc
    else:
        with out.open('x')as f:json.dump(doc,f,indent=2,sort_keys=True)
if __name__=='__main__':run()
