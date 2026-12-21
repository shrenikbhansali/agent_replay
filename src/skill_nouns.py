"""Public vocabulary only. This module does not read a game file."""
from pathlib import Path
import ast,json,re,hashlib
ROOT=Path(__file__).resolve().parents[1]
L=ROOT/'external/cl-code/alfworld--alfworld/alfworld/gen/constants.py'
DST=ROOT/'results/skills'
VOC=DST/'nouns.json'
EXCLUDE={'knife','butterknife'}
def public_names():
    d={}
    for v in ast.parse(L.read_text()).body:
        if isinstance(v,ast.Assign) and len(v.targets)==1 and isinstance(v.targets[0],ast.Name):
            s=v.targets[0].id
            if s in ['OBJECTS','RECEPTACLES','MOVABLE_RECEPTACLES','OPENABLE_CLASS_LIST']:
                d[s]=set(ast.literal_eval(v.value))
    loc=d['RECEPTACLES'].union({'Sink','Bathtub'})-d['MOVABLE_RECEPTACLES']
    targets=d['OBJECTS']-loc
    def normalize(data):
        return {x.lower():re.sub(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])',' ',x).lower()
                for x in sorted(data)if x.lower() not in EXCLUDE}
    return dict(target=normalize(targets),location=normalize(loc),openable=[x.lower()for x in sorted(d['OPENABLE_CLASS_LIST'])],
        sha=hashlib.sha256(L.read_bytes()).hexdigest())
def prompt(t,l,k):
    if k==0:return f'I am looking for a {t} at home. Is a {l} a likely place to check? Reply yes or no.\nAnswer:'
    if k==1:return f'Task: find the {t} in this room.\nProposed action: search the {l}.\nWould you try this location first? Answer yes or no.\nAnswer:'
    if k==2:return f'An agent is searching a household for a {t}. Is it common to find a {t} in or on a {l}? Answer yes or no.\nAnswer:'
    raise ValueError(k)
if __name__=='__main__':
    v=public_names()
    print(len(v['target']),len(v['location']),v['sha'])
    VOC.write_text(json.dumps(v,indent=2)+'\n')
