"""Reconcile the frozen manuscript, archive, advice and blind reviews. Run at the repo root."""
from pathlib import Path
import json, re, sys, subprocess, tempfile, zipfile
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'history'))
from check import digest,check,scores

paper=Path('paper/ranking-disclosure-fixed')
prev=here.parent/'draft-v10'
advice=here.parent/'writing-v10'
pdf=paper/'paper.pdf'
version=(here/'VERSION.md').read_text()
request=(here/'REQUEST.md').read_bytes()
raw=subprocess.check_output(['pdftotext','-raw',str(pdf),'-'])
assert raw.count(b'\x0c')==25 and request.count(raw)==1
assert digest(pdf) in version and digest(here/'REQUEST.md') in version
assert digest(here/'ROLE.md')==digest(prev/'ROLE.md')!=digest(advice/'ROLE.md')
assert request.split(raw)[0]==(prev/'REQUEST.md').read_bytes()[:request.index(raw)]
for script in ('coverage','coverage_counts','joint_audit','histogram_check','crosscheck','rounded','census','fixed','pointcheck','pointwise','sensitivity'):
    assert (paper/(script+'.py')).read_bytes().strip() in request.split(raw)[1]
assert digest(prev/'fixed.py')==digest(paper/'fixed.py')
assert (paper/'widths.json').read_bytes() in request.split(raw)[1]
assert digest(prev/'REQUEST.md')!=digest(here/'REQUEST.md')
with zipfile.ZipFile(here.parent/'artifacts/draft-v10b.zip') as z:
    assert z.testzip() is None
    for p in paper.iterdir():
        if p.is_file() and p.suffix in {'.py','.tex','.bib','.pdf','.sh','.json','.gz'}:
            assert z.read(str(p))==p.read_bytes()
imgs=lambda d:[digest(f) for f in sorted(d.glob('p-*.jpg'))]
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)
    subprocess.run(['pdftoppm','-r','135','-jpeg','-jpegopt','quality=87','-f','1','-l','8',
                    str(pdf),str(path/'p')],check=True)
    assert imgs(path)==imgs(here) and len(imgs(here))==8 and all(x in version for x in imgs(here))
with tempfile.TemporaryDirectory() as tmp:
    subprocess.run([sys.executable,'-B',str(advice/'packet.py'),tmp],check=True)
    assert digest(Path(tmp)/'REQUEST.md')==digest(advice/'REQUEST.md')
    assert imgs(Path(tmp))==imgs(advice) and len(imgs(advice))==2
print('Verified identical PDF and paper files in archive, 25 pages, 8 blind images, role, advice inputs.')
for who in ('claude','codex'):
    check(advice,who,1,advice/'ROLE.md',digest(advice/'REQUEST.md'),imgs(advice))
    print('Advice',who,'checked.')
    records=[json.loads(p.read_text()) for p in sorted(here.glob(who+'-*.json'))]
    for a in records:
        for field in ('request_sha256','role_sha256','images_sha256','stdin_sha256','model','effort'):
            assert a[field]==records[0][field]
    if '--inputs' in sys.argv:continue
    assert sum(a['state']=='received' for a in records)==1
    check(here,who,len(records),here/'ROLE.md',digest(here/'REQUEST.md'),imgs(here))
    print(who,'soundness, excitement, overall from V10 to V10b',scores(prev/(who+'.md')),scores(here/(who+'.md')))
if '--inputs' not in sys.argv:
    for href in re.findall(r'\]\(([^)]+)\)',(here/'README.md').read_text()):
        assert (here/href.split('#')[0]).exists(),href
    print('Verified review identities, inputs, responses and links.')
