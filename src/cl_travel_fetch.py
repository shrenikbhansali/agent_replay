"""Download the benchmark's public offline search returns only. No remote executables."""
import json
from cl_download import get,records,sources,DEST
from pathlib import Path
repo='osunlp/TravelPlanner'
m=json.loads((DEST/'osunlp--TravelPlanner.json').read_text())
assert m['repo']==repo and m['card']['license']=='cc-by-4.0'
state=Path(__file__).resolve().parents[1]/'env'/'cl_travel.json'
m['files']=[x for x in m['files']if x['rfilename']=='README.md'or x['rfilename'].endswith('_ref_info.jsonl')]
assert len(m['files'])==4
if state.exists():assert m==json.loads(state.read_text())
else:state.write_text(json.dumps(m,indent=2)+'\n')
if __name__=='__main__':
    records['travel']=m
    sources['travel']=repo
    get('travel')
