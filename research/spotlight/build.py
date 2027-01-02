"""Assemble the two chat handoffs from the fixed research snapshot without network access."""
import argparse
import csv
import hashlib
import io
import os
import time
import json
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = '77d79f20edc03e7cc235d3ea53a33e12da6e1f53'
OLD = 'paper/archives/paper-1-iterations.zip'
NEW = [
    ('d275d622', 'reviews/v4/eplus/blind.pdf', 13, 'First blind review', '9c21d18521d3'),
    ('d275d622', 'paper/eplus/review.pdf', 15, 'Second blind review', '015828911cc5'),
    ('d275d622', 'paper/eplus/correct.pdf', 15, 'Second reading copy', '0d8b2dffd0d4'),
    ('e3cef1e6', 'paper/eplus/review.pdf', 16, 'Latest anonymous, unscored', '0bf5a5faf61a'),
    ('e3cef1e6', 'paper/eplus/correct.pdf', 16, 'Latest reading copy', 'a523a94c6fe2'),
]
ARCHIVES = {
    'data': ['results', 'research/forecast'],
    'materials': ['*.md', 'paper', 'prereg', 'notes', 'src', 'jobs', 'reviews',
                  'directions', 'revisions', 'demo', 'tests'],
}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def put(z, name, data, store=False):
    info = zipfile.ZipInfo(name, (2027, 1, 2, 3, 19, 18))
    info.external_attr = 0o100600 << 16
    z.writestr(info, data, compress_type=zipfile.ZIP_STORED if store else zipfile.ZIP_DEFLATED)


def pack(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = 0o600
    tar.addfile(info, io.BytesIO(data))


def pages(data):
    raw = subprocess.run(['pdftotext', '-enc', 'UTF-8', '-', '-'],
                         input=data, check=True, stdout=subprocess.PIPE).stdout.decode()
    return [p.strip() + '\n' for p in raw.rstrip('\f').split('\f')]


def manuscripts(work, reading):
    records = []
    prefix = 'paper-1-iterations/'
    with zipfile.ZipFile(io.BytesIO(git('show', f'{BASE}:{OLD}'))) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read(prefix+'manifest.csv').decode('utf-8-sig'))))
        assert len(rows) == 68
        for row in rows:
            pdf = archive.read(prefix+row['file'])
            assert digest(pdf) == row['sha256']
            records.append((row, pdf))
    for rev, name, n, version, sha in NEW:
        commit, when = git('show', '-s', '--date=format-local:%Y-%m-%dT%H:%M:%SZ',
                           '--format=%H %cd', rev).decode().split()
        pdf = git('show', f'{commit}:{name}')
        assert digest(pdf).startswith(sha)
        row = dict(file=name, group='E+', title='Correct Answers, Different Lessons: What Verification Leaves Uncontrolled',
                   version='E+ · ' + version, pages=n, utc=when, commit=commit, origin=name,
                   source_url='', sha256=digest(pdf))
        records.append((row, pdf))
    # Numbering follows the chronological register, irrespective of the folder order in the old ZIP.
    assert len(set(row['sha256'] for row, _ in records)) == 73
    order = [64, 63, 72, 73, 70, 71, 69, 68, 67, 66, 65, 61, 62]
    order += [n for n in range(1, 74) if n not in order]
    catalog = []
    for number, (row, pdf) in enumerate(records, 1):
        ident = f'{number:02d}'
        text = pages(pdf)
        assert len(text) == int(row['pages']), (number, len(text), row['pages'])
        for i, page in enumerate(text, 1):
            put(reading, f'pages/{ident}/{i:03d}.txt', page)
        catalog.append(dict(id=ident, exact_pdf=f'{ident}.pdf', **row))
    put(reading, 'DRAFTS.csv', csv_bytes(catalog))
    with tarfile.open(work/'Drafts.tar', 'w') as tar:
        pack(tar, 'DRAFTS.csv', csv_bytes(catalog))
        for index in order:
            pack(tar, f'{index:02d}.pdf', records[index-1][1])
    assert catalog[63]['sha256'] == json.loads(git('show', BASE+':reviews/v4/extensions/training/manifest.json'))['anonymous_sha256']
    print('73 unique PDFs,', sum(int(row['pages']) for row in catalog), 'pages', flush=True)
    return {row['sha256']: row['exact_pdf'] for row in catalog}


def documents(work, reading, pdfs):
    sections, inventory = [], []
    seen = set()
    with tarfile.open(work/'Support.tar', 'w') as support:
        for source in ('data', 'materials'):
            with tarfile.open(work/(source+'.tar')) as tar:
                for entry in tar:
                    name = entry.name
                    if not entry.isfile() or name in seen or name == OLD:
                        continue
                    seen.add(name)
                    content = tar.extractfile(entry).read()
                    sha = digest(content)
                    path = Path(name)
                    root = path.parts[0]
                    # Keep source paths for selective lookup. Full outputs retain the Git snapshot.
                    text = (path.suffix in {'.md', '.tex', '.bib'} or root == 'prereg'
                            or name == 'paper/eplus/evidence_manifest.csv'
                            or name.startswith(('research/forecast/protocols/', 'research/forecast/reports/'))
                            or (root == 'reviews' and path.suffix in {'.json', '.sha256'})
                            or name.endswith('/batches.tsv')
                            or name == 'results/v4/jobs.csv')
                    if name.startswith('paper/eplus/supplement/') and path.suffix == '.npz':
                        put(reading, name, content, store=True)
                    if text:
                        put(reading, name, content)
                        if name in {'PAPER_1_MASTER_RESULTS.md', 'PAPER_1_REVISION_HISTORY.md',
                                    'CAMPAIGN_V4.md', 'RESULTS_LEDGER.md', 'CAMPAIGN.md', 'CAMPAIGN_2.md'}:
                            lines = content.decode().splitlines()
                            headings = [(i, line) for i, line in enumerate(lines, 1) if re.match('^#{1,4} ', line)]
                            for i, (start, title) in enumerate(headings):
                                end = headings[i+1][0]-1 if i+1 < len(headings) else len(lines)
                                sections.append(dict(path=name, start=start, end=end, heading=title))
                    if root == 'reviews' and path.suffix == '.pdf' and sha not in pdfs:
                        for i, page in enumerate(pages(content), 1):
                            put(reading, f'review-pages/{name}/{i:03d}.txt', page)
                    if name == 'reviews/v4/submissions.zip':
                        # The actual B packet is draft 43. Exclude page screenshots and the unrelated ranking packet.
                        with zipfile.ZipFile(io.BytesIO(content)) as packet:
                            assert pdfs[digest(packet.read('branch/paper.pdf'))] == '43.pdf'
                            for item in packet.namelist():
                                if item.endswith('.md') or item == 'branch/submission.txt':
                                    put(reading, 'reviews/v4/submissions/'+item, packet.read(item))
                        continue
                    if source == 'data':
                        location = 'Results.tar.xz'
                    elif text:
                        location = 'Reading.zip'
                    elif sha in pdfs:
                        location = 'Drafts.tar.xz/' + pdfs[sha]
                    elif (root in {'src', 'jobs', 'tests', 'reviews', 'notes'}
                          or (root == 'demo' and path.suffix in {'.py', '.json', '.csv', '.npz'})
                          or (root == 'directions' and path.suffix in {'.json', '.py'})
                          or (root == 'paper' and path.suffix in {'.py', '.json', '.csv', '.npz', '.sh', '.zip'}
                              and path.parts[1] not in {'matching', 'shuffle', 'every-ranking'})):
                        pack(support, name, content)
                        location = 'Support.tar.xz'
                    else:
                        continue
                    inventory.append(dict(path=name, bundle=location, size=len(content), sha256=sha))
    put(reading, 'SECTIONS.csv', csv_bytes(sections))
    put(reading, 'INVENTORY.csv', csv_bytes(inventory))
    expected = {n.decode() for n in git('ls-tree', '-r', '-z', '--name-only', BASE, 'results',
                                        'research/forecast', 'reviews', 'notes', 'prereg').split(b'\0') if n}
    assert expected - {r['path'] for r in inventory} == {'reviews/v4/submissions.zip'}
    assert len([name for name in seen if name.startswith('reviews/') and name.endswith('.md')]) == 182
    print(len(inventory), 'source paths', flush=True)


def prepare(work):
    for name, paths in ARCHIVES.items():
        snapshot = work/(name+'.tar')
        if not snapshot.exists():
            git('archive', '--format=tar', '-o', str(snapshot), BASE, '--', *paths)
        with snapshot.open('rb') as f:
            assert subprocess.check_output(['git', 'get-tar-commit-id'], stdin=f).decode().strip() == BASE
    with zipfile.ZipFile(work/'Reading.zip', 'w') as reading:
        pdfs = manuscripts(work, reading)
        documents(work, reading, pdfs)
    for name, level in [('Drafts', '6'), ('Support', '3'), ('data', '3')]:
        path = work/(name+'.tar')
        if name != 'data' or not (work/'data.tar.xz').exists():
            subprocess.run(['xz', '-T1', '-f', '-k', '-'+level, str(path)], check=True)
        print(name, path.with_suffix('.tar.xz').stat().st_size, flush=True)


def assemble(work, out):
    out.mkdir(parents=True, exist_ok=True)
    for full in (False, True):
        name = 'paper-1-spotlight' + ('-full' if full else '') + '.zip'
        path = out/name
        files = {'Reading.zip': 'Reading.zip', 'Drafts.tar.xz': 'Drafts.tar.xz'}
        if full:
            files.update({'Results.tar.xz': 'data.tar.xz', 'Support.tar.xz': 'Support.tar.xz'})
        with zipfile.ZipFile(path, 'w') as z:
            for item in ('00_START_HERE.md', '01_EVIDENCE_MAP.md', 'lookup.py'):
                put(z, item, (HERE/item).read_bytes())
            for item, src in files.items():
                put(z, item, (work/src).read_bytes(), store=True)
            put(z, 'SHA256SUMS', ''.join(
                digest((work/src).read_bytes())+'  '+item+'\n' for item, src in files.items()))
        print(path, path.stat().st_size, digest(path.read_bytes()), flush=True)


if __name__ == '__main__':
    os.environ['TZ'] = 'UTC'
    time.tzset()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, help='Private staging directory to retain extracted data')
    parser.add_argument('--out', type=Path, default=ROOT/'paper/archives')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = (args.workspace or Path(tmp)).resolve()
        work.mkdir(mode=0o700, parents=True, exist_ok=True)
        prepare(work)
        assemble(work, args.out)
