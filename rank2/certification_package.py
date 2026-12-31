"""Package the review paper and evidence without raw examples or account metadata."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,re,sys
root=Path(__file__).resolve().parents[1]
src=root/'reviews/rank2/artifacts'
base=src/'draft-v2.zip'

def package(name):
    files={}
    with zipfile.ZipFile(base) as z:
        for p in z.namelist():
            if p.startswith('paper/') or p=='SHA256SUMS':continue
            files[p]=z.read(p)
    def add(p):
        assert not p.startswith(('/','.')) and '..' not in p.split('/')
        files[p]=(root/p).read_bytes()
    paper='paper/ranking-certification'+('' if name=='draft-v4' else '-final')
    for p in (root/paper).iterdir():
        if p.is_file() and p.suffix in {'.py','.bib','.tex','.pdf','.sh'}:
            add(str(p.relative_to(root)))
    for k in json.loads((root/paper/'build/inputs.json').read_bytes()):add(k)
    for k in ('verify_gpqa.py','verify_joint.py','verify_sixteen.py','test_verify_joint.py',
              'check_printed.py'):
        add('rank2/'+k)
    for k in ('gpqa_certificate','gpqa_replay','verify_joint','verified_sixteen','sixteen_ordinals',
              'ppe_dev','check_opponent','opponent_assess','half_lead'):
        add('rank2/evidence/'+k+'.json')
    for k in ('history','reports'):add('prereg/rank2_opponent_'+k+'.json')
    report=json.loads(files['prereg/rank2_opponent_reports.json'])
    for lp,rows in report['directions'].items():
        for k,d in rows.items():
            fn=f'{lp}_{k}.json'
            p=(root/'.bench/rank2'/report['job']/fn).read_bytes()
            assert sha256(p).hexdigest()==d['proof']
            files['rank2/evidence/translation/'+fn]=p
    readme=files['README.md'].decode()
    files['README.md']=("""# Every Reward Model Ranking from the Same Answers, Twice

## The two rankings

The paper is in paper/ranking-certification. The three checks below use the Python 3.10+ standard library. Run from the package root. Supply an empty private folder as STORE or use the two public files described in [the distribution notes](rank2/verify_gpqa.md) and omit --download.

~~~bash
python3 -B rank2/verify_gpqa.py STORE --download
python3 -B rank2/verify_joint.py STORE --within-generator
python3 -B rank2/verify_sixteen.py STORE
~~~

The first check rebuilds the legal assignments, common ranking certificate and sharp lead. The second rebuilds the score exchanges from the public inputs, checks their invariants and replays all 169 placements per certificate. The third verifies the two completions behind Figure 1, including all rounding cells, empirical calibration and the opposite leads. No optimizer is used by these checks. For the third check the optional import flag is only for the original conversion of search records. The ordinal certificate is already included.

## Translation and selection

Run the following to check the 15 translation reports and frozen decisions against the saved aggregate curves. The historical and bootstrap checks relied on separate access to licensed human ratings. The report-level check does not reconstruct those inputs.

~~~bash
python3 -B -m rank2.check_printed
python3 -B -m unittest rank2.test_verify_joint
~~~

## Checking the report-design results
"""+readme[readme.index('\nExtract into'):].replace('paper/ranking-reports','paper/ranking-certification').replace('Figure 1,','the four-row example,')).encode()
    files['README.md']=files['README.md'].replace(b'paper/ranking-certification',paper.encode())
    for k,data in files.items():
        if re.search(rb'sbhansali|shrenik|/storage/ice1|research-acl-ranking|research-acl-v4|github.com/[^/]+/agent_replay',data,re.I):
            raise ValueError(k)
    files['SHA256SUMS']=''.join(f'{sha256(v).hexdigest()}  {p}\n' for p,v in sorted(files.items())).encode()
    target=src/(name+'.zip')
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):
            it=zipfile.ZipInfo(k,(2026,12,31,0,0,0))
            it.compress_type=zipfile.ZIP_DEFLATED
            it.external_attr=(0o755 if k.endswith('.sh') else 0o644)<<16
            z.writestr(it,v)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None and z.read(paper+'/paper.pdf')==(root/paper/'paper.pdf').read_bytes()
    print('Verified',len(files),target.name,target.stat().st_size,sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':package(sys.argv[1])
