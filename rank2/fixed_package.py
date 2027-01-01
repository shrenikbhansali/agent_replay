"""Build the anonymous disclosure supplement from the verified archive and current paper."""
from pathlib import Path
from hashlib import sha256
import zipfile,json,re

root=Path(__file__).resolve().parents[1]
src=root/'reviews/rank2/artifacts'
paper=Path('paper/ranking-disclosure-fixed')

def package():
    with zipfile.ZipFile(src/'draft-v9.zip') as z:
        files={p:z.read(p) for p in z.namelist() if not p.startswith('paper/ranking-proof/')
               and p not in {'SHA256SUMS','README.md','rank2/verify_proof.sh'}}
        notes=z.read('README.md').decode().split('## The two rankings\n')[1]
    for path in (root/paper).iterdir():
        if path.is_file() and path.suffix in {'.tex','.pdf','.bib','.py','.sh','.gz','.json'}:
            files[str(path.relative_to(root))]=path.read_bytes()
    for k,v in json.loads((root/paper/'build/inputs.json').read_bytes()).items():
        assert sha256(files[k]).hexdigest()==v,k
    run='rank2/verify_disclosure.sh'
    files[run]=(root/'rank2/verify_fixed.sh').read_bytes()
    intro="""# When Does a Best-of-K Leaderboard Determine the Winner?

[Manuscript](paper/ranking-disclosure/paper.pdf)

## Check the results

Extract the archive to an empty folder. From its root, run `bash rank2/verify_disclosure.sh` with Python 3.10 or later, assertions enabled and GNU sha256sum. The command checks file integrity, reader tests, exact bounds, the table and figure counts, grid proofs, masked reports, translation, synthetic examples and published tables. The optional argument is a directory with two pinned public PPE files for the four additional GPQA checks below. The script works offline. The prompt bands enter as archived estimates.

## Try a different table

~~~bash
cd paper/ranking-disclosure
python3 -B joint_audit.py example.json --write myproof.json
python3 -B joint_audit.py example.json --check myproof.json
cd ../..
~~~

The example uses the five printed columns for the two M7 judges. The output gives exact fractions in percentage points. PRM leads by at least 1.659 points at 28. In a copy of the input, omit the coverage field and generate a new proof. The minimum PRM lead drops below −1.22 points. Use exact fractions for f1 and for coverage if available. "exact" expects finite-pool means rounded to nearest, interpreted as closed cells. For other known error bounds use "bounds" with explicit closed intervals in probability units. The endpoints allow arbitrary row counts, as specified in the paper. A positive minimum proves a strict winner. A zero minimum allows a tie at the boundary.

## Locate a result

These scripts are in `paper/ranking-disclosure`. Run with `python3 -B`.

| Topic | Scripts | Expected finding |
|---|---|---|
| Coverage example | coverage.py, test_joint_audit.py | Three printed cells and one statistic guarantee 1.324 points. |
| Figure 2 and Table 1 | census.py, histogram_check.py | 251, 316 and 377 winners. The corresponding numbers of guaranteed leads above the band are 2, 8 and 15. |
| Prediction and requests | sharp.py, decisions.py, losses.py | Both interpolators pick 515 winners. Requesting 264 columns changes zero choices. |
| Disclosure design | spacing.py | 54, 70 and 75 strict winners on 80 common omissions. |
| Pairing theorem | patterns.py | Same pairing totals with opposing leads at sizes 3 through 32. |

The census verifies the saved map and exact certificates, including the rounded coverage sensitivity. No optimizer is needed for verification. The optional original search code in derive.py has additional dependencies. The two published comparisons are checked by the package verifier. The offline reviewer can also run `python3 -B -m rank2.check_gaps` for the individual table endpoints and `python3 -B rank2/rubric3.py` for both constructions at three.

## The two rankings
"""
    intro=intro.replace('paper/ranking-disclosure',str(paper)).replace('four additional GPQA checks below','four GPQA checks below and the fixed IFEval verification').replace('## Locate a result','''## Check the fixed-row result and interval sensitivity

From the package root, run python3 -B paper/ranking-disclosure-fixed/fixed.py STORE using the same two pinned files as for GPQA. It checks one change vector for both judges, reconstructs all swaps from the public scores, checks every printed cell, and verifies reversals at 23 through 30. Run sensitivity.py and pointcheck.py from the paper folder for both sets of threshold counts. The offline verification checks implications of the archived band estimates. The optional pointwise.py script requires the private panel caches and original NumPy environment to replay the same draws. Its three input directories contain the deployment panel files, generator files and preprocessed PPE files. Give a fresh output file as its fourth argument.

## Locate a result''')
    files['README.md']=(intro+notes.replace('paper/ranking-proof',str(paper)).replace('python3 -B display.py','mkdir -p build\npython3 -B display.py')).encode()
    for k,v in files.items():
        assert not k.startswith(('/', '.')) and '..' not in k.split('/')
        if re.search(rb'sbhansali|shrenik|/storage/ice1|research-acl-ranking|research-acl-v4|github.com/[^/]+/agent_replay',v,re.I):
            raise ValueError(k)
    files['SHA256SUMS']=''.join(f'{sha256(v).hexdigest()}  {k}\n' for k,v in sorted(files.items())).encode()
    target=src/'draft-v10b.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in sorted(files.items()):
            it=zipfile.ZipInfo(k,(2027,1,1,0,0,0))
            it.compress_type=zipfile.ZIP_DEFLATED
            it.external_attr=(0o755 if k.endswith('.sh') else 0o644)<<16
            z.writestr(it,v)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert z.read(str(paper/'paper.pdf'))==(root/paper/'paper.pdf').read_bytes()
    print('Verified',len(files),target.name,target.stat().st_size,sha256(target.read_bytes()).hexdigest())

if __name__=='__main__':package()
