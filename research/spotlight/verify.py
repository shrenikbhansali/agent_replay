"""Test both finished uploads and compare all indexed research files to Git."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import tarfile
import zipfile

from build import BASE, HERE, OLD, ROOT, digest, git
from lookup import run


def records(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig'))))


def checked(path):
    z = zipfile.ZipFile(path)
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode().splitlines():
        sha, name = line.split('  ', 1)
        assert digest(z.read(name)) == sha, name
    for name in ('00_START_HERE.md', '01_EVIDENCE_MAP.md', 'lookup.py'):
        assert z.read(name) == (HERE/name).read_bytes(), name
    return z


def inspect(full):
    git_ids = {}
    for item in git('ls-tree', '-rz', BASE).decode().split('\0'):
        if item:
            head, name = item.split('\t', 1)
            git_ids[name] = head.split()[2]
    reading = zipfile.ZipFile(io.BytesIO(full.read('Reading.zip')))
    assert reading.testzip() is None
    assert len(reading.namelist()) == len(set(reading.namelist()))
    manifest = records(reading, 'DRAFTS.csv')
    original = zipfile.ZipFile(io.BytesIO(git('show', BASE+':'+OLD)))
    first = records(original, 'paper-1-iterations/manifest.csv')
    assert [d['sha256'] for d in manifest[:68]] == [d['sha256'] for d in first]
    assert len(manifest) == 73
    index = {row['path']: row for row in records(reading, 'INVENTORY.csv')}
    tracked = {p for p in git_ids if p.startswith(('results/', 'research/forecast/', 'notes/',
                                                   'reviews/', 'prereg/'))} - {'reviews/v4/submissions.zip'}
    assert tracked <= set(index)
    assert all(p in reading.namelist() for p in git_ids if p.startswith('reviews/') and p.endswith('.md'))

    def compare(name, data):
        assert digest(data) == index[name]['sha256'], name
        assert hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == git_ids[name], name
        del index[name]

    for name in list(index):
        if index[name]['bundle'] == 'Reading.zip':
            compare(name, reading.read(name))
    for archive in ('Drafts.tar.xz', 'Results.tar.xz', 'Support.tar.xz'):
        count = 0
        with tarfile.open(fileobj=io.BytesIO(full.read(archive)), mode='r|xz') as tar:
            for member in tar:
                assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
                if not member.isfile():
                    assert member.isdir()
                    continue
                content = tar.extractfile(member).read()
                if archive == 'Drafts.tar.xz':
                    if member.name == 'DRAFTS.csv':
                        assert content == reading.read(member.name)
                        continue
                    draft = manifest[int(member.name.split('.')[0])-1]
                    assert draft['exact_pdf'] == member.name and digest(content) == draft['sha256']
                    for i in range(1, int(draft['pages'])+1):
                        assert reading.read(f"pages/{draft['id']}/{i:03d}.txt").strip()
                    for name in [n for n in index if index[n]['bundle'] == archive+'/'+member.name]:
                        compare(name, content)
                else:
                    compare(member.name, content)
                count += 1
        print(archive, count, 'files verified')
    assert not index, list(index)[:10]
    for command, key, start, length, expected in (
        ('page', '63', 1, 1, 'One Token'), ('read', 'claude', 57, 24, 'Weaknesses'),
        ('read', 'codex', 44, 21, 'weaknesses'), ('read', 'results', 58, 17, '1,034'),
        ('read', 'b1', 1, 18, 'BM25'), ('sections', 'results', 1, 1, 'Forecast and retrieval'),
        ('files', 'B1_grades', 1, 1, 'B1_grades.csv'), ('find', 'magnitude equivalence', 1, 1, 'magnitude')):
        assert expected in run(reading, (command, key, start, length)), key
    print('Verified every registered draft and page, review coverage, source bytes and lookup examples.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'paper/archives')
    out = parser.parse_args().out
    with checked(out/'paper-1-spotlight-full.zip') as full, checked(out/'paper-1-spotlight.zip') as compact:
        for name in compact.namelist():
            if name != 'SHA256SUMS':
                assert compact.read(name) == full.read(name)
        inspect(full)
