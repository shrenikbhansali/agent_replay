"""Package the review paper and evidence without raw examples or account metadata."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,re,sys
root=Path(__file__).resolve().parents[1]
src=root/'reviews/rank2/artifacts'
base=src/'draft-v2.zip'

def package(name):
    if name not in ('draft-v5','submission','edited','draft-v8','draft-v9'):raise ValueError('For v4 use the packaging code and source at 9446f8b4')
    files={}
    with zipfile.ZipFile(base) as z:
        for p in z.namelist():
            if p.startswith('paper/') or p=='SHA256SUMS':continue
            files[p]=z.read(p)
    def add(p):
        assert not p.startswith(('/','.')) and '..' not in p.split('/')
        files[p]=(root/p).read_bytes()
    paper='paper/ranking-certification-final' if name=='draft-v5' else 'paper/ranking-submission'
    if name=='edited':paper='paper/ranking-edited'
    if name in ('draft-v8','draft-v9'):
        paper='paper/ranking-v6-theory' if name=='draft-v8' else 'paper/ranking-proof'
        add('rank2/check_gaps.py')
        add('rank2/evidence/reporting/gap_witnesses.json.gz')
    for p in (root/paper).iterdir():
        if p.is_file() and p.suffix in {'.py','.bib','.tex','.pdf','.sh'}:
            add(str(p.relative_to(root)))
    for k in json.loads((root/paper/'build/inputs.json').read_bytes()):add(k)
    for k in ('verify_gpqa.py','verify_joint.py','verify_sixteen.py','test_verify_joint.py',
              'verify_three.py','reader.py','check_printed.py'):
        add('rank2/'+k)
    for k in ('gpqa_certificate','gpqa_replay','verify_joint','verified_sixteen','sixteen_ordinals',
              'ppe_dev','check_opponent','opponent_assess','half_lead'):
        add('rank2/evidence/'+k+'.json')
    for k in ('history','reports'):add('prereg/rank2_opponent_'+k+'.json')
    report=json.loads(files['prereg/rank2_opponent_reports.json'])
    for lp,rows in report['directions'].items():
        for k,d in rows.items():
            fn=f'{lp}_{k}.json'
            with zipfile.ZipFile(src/'draft-v4.zip') as old:
                p=old.read('rank2/evidence/translation/'+fn)
            assert sha256(p).hexdigest()==d['proof']
            files['rank2/evidence/translation/'+fn]=p
    readme=files['README.md'].decode()
    files['README.md']=("""# Which Reward Model Wins at 32? What Leaderboards Can Certify

## Verification guide

[Read the paper](paper/ranking-certification/paper.pdf) or use the map below to verify a specific result. All commands assume the working directory is the package root. Verify the file digests with `sha256sum -c SHA256SUMS`.

| Manuscript | Check | Expected result |
|---|---|---|
| Section 2.1 | `verify_gpqa.py` with `evidence/gpqa_certificate.json` | 13 bases, 132 switches each, zero common shifts, margin 128/2560 |
| Section 2.2 | `verify_joint.py` | 169 placements, at most 86 changed cells per model, minimum lead 157/6 rows |
| Figure 1 | `verify_sixteen.py` with `evidence/sixteen_ordinals.json` | 208 unchanged printed entries per completion, opposite leads of 11.5 rows |
| Section 4.1 | `verify_three.py` | Leader index 1, margin at least 1797/3100 percentage points |
| Table 1 and Section 6 | `python3 -B -m rank2.release_check` | Grid bounds, 94 masked disclosures, published rubric and prompt checks pass |
| Translation | `python3 -B -m rank2.check_printed` | All 15 reports agree with the saved aggregate curves |
| Abstract and tables | `audit.py` as below | Counts, bootstrap comparison, three-column bound, numerical tables and eight-page main body |

The scripts and their evidence files above are relative to `rank2/`. The paper audit is inside the paper directory. With no external data, the last three checks and the saved arithmetic of Section 4.1 work offline. The optimality check assumes the analytic ordering lemma in the appendix. The bootstrap comparison uses saved interval widths. It does not rerun resampling.


## The two rankings

The paper is in paper/ranking-certification. The four checks below use the Python 3.10+ standard library. Run from the package root. Supply an empty private folder as STORE or use the two public files described in [the distribution notes](rank2/verify_gpqa.md) and omit --download.

~~~bash
python3 -B rank2/verify_gpqa.py STORE --download
python3 -B rank2/verify_joint.py STORE --within-generator
python3 -B rank2/verify_sixteen.py STORE
python3 -B rank2/verify_three.py STORE
~~~

The first check rebuilds the legal assignments, common ranking certificate and sharp lead. The second rebuilds the score exchanges from the public inputs, checks their invariants and replays all 169 placements per certificate. The third verifies the two completions behind Figure 1, including all rounding cells, empirical calibration and the opposite leads. The fourth reconstructs the three printed columns from the public data, checks all 32 coefficients and compares the guarantee with the full panel. No optimizer is used by these checks. For the third check the optional import flag is only for the original conversion of search records. The ordinal certificate is already included.

## Translation and selection

Run the following to check the 15 translation reports and frozen decisions against the saved aggregate curves. The historical and bootstrap checks relied on separate access to licensed human ratings. The report-level check does not reconstruct those inputs.

~~~bash
python3 -B -m rank2.check_printed
python3 -B -m unittest rank2.test_verify_joint
~~~

## Checking the report-design results
"""+readme[readme.index('\nExtract into'):].replace('paper/ranking-reports','paper/ranking-certification').replace('Figure 1,','the four-row example,')).encode()
    files['README.md']=files['README.md'].replace(b'paper/ranking-certification',paper.encode())
    if name in ('submission','edited','draft-v8','draft-v9'):
        files['README.md']=files['README.md'].replace(b'| Table 1 and Section 6', b'| Section 4.1, two columns | Run the paper audit below after checking the printed values with `verify_three.py` | Lead at least 199/775 percentage points, using 30 and 31 only |\n| Table 1 and Section 6')
    if name in ('edited','draft-v8','draft-v9'):
        changes=[
            (b'What Leaderboards Can Certify', b'What Pairwise Scores and Short Tables Can Certify'),
            (b'| Section 2.1 |', b'| Appendix A.1 (opponents) |'),
            (b'| Section 2.2 |', b'| Appendix A.1 (score exchanges) |'),
            (b'three-column bound, numerical tables', b'two- and three-column bounds, IFEval paired comparison, numerical tables'),
        ]
        for old,new in changes:
            assert old in files['README.md']
            files['README.md']=files['README.md'].replace(old,new)
    if name in ('draft-v8','draft-v9'):
        readme=files['README.md'].decode()
        heading='# What Pairwise Leaderboards Reveal About Best-of-K and How to Certify a Winner at an Unreported Budget'
        readme=heading+readme[readme.index('\n'):]
        readme=readme.replace('Table 1 and Section 6', 'Table 1 and Section 5').replace('IFEval paired comparison','paired reporting comparison')
        pos=readme.index('| Figure 1 |')
        readme=readme[:pos]+'''| Section 2.3 and Appendix B | `python3 -B paper/ranking-v6-theory/patterns.py` | Solved sets, constant matching totals and opposite leads on all K from 3 through 32 |
| Section 6.2 and Appendix K | `python3 -B -m rank2.check_gaps` | 12,906 rational endpoints. 138 and 193 certified winners on 242 common omissions |
| Section 6.2, panel breakdown | `python3 -B paper/ranking-v6-theory/gaps.py` | Counts from saved summaries, including all 16 panels |
| Section 5.1, three and five | `python3 -B rank2/rubric3.py` and `python3 -B rank2/rubric5.py` | Two distinct winners at three and a certificate at five |
'''+readme[pos:]
        if name=='draft-v9':
            add('rank2/verify_proof.sh')
            readme=readme.replace(heading,'# When Does a Leaderboard Prove Who Wins at Best-of-K?')
            lead = readme.index('\n')
            readme=readme[:lead]+'''

For one offline check from the package root, run `bash rank2/verify_proof.sh` with Python 3.10+ and GNU sha256sum. It checks file integrity, tests, grid proofs, the sharp counts, masked results, translation, synthetic examples and published tables. For the four additional GPQA checks, supply the directory with the local pinned files as the sole argument. Input preparation and optional PDF display checks are described below. The script performs no download.
'''+readme[lead:]
            readme=readme.replace('paper/ranking-v6-theory',paper)
            pos=readme.index('| Figure 1 |')
            readme=readme[:pos]+'''| Section 6.2, sharpness and interpolation | `python3 -B paper/ranking-proof/sharp.py` | Both interpolation choices correct on 515 omissions. 264 ambiguous, 183 with minimum worst loss above 1 pp |
| Section 6.2, simple spacing | `python3 -B paper/ranking-proof/spacing.py` | 54, 70 and 75 strict winners on the same 80 omissions |
'''+readme[pos:]
        files['README.md']=readme.encode()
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
