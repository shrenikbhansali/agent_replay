"""Build an offline reader for the master results and its local source records."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess

import markdown

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MASTER = 'PAPER_1_MASTER_RESULTS.md'
OUTPUT = HERE / 'build' / 'index.html'
PREFIX = Path(os.path.relpath(ROOT, OUTPUT.parent)).as_posix() + '/'
LEDGERS = {'CAMPAIGN.md', 'CAMPAIGN_2.md', 'CAMPAIGN_V4.md', 'RESULTS_LEDGER.md',
           'CHECKIN1_RESULTS.md', 'CHECKIN1_PROGRESS.md', 'CHECKIN1_SYNTHESIS.md',
           'PAPER_STATUS.md', 'RESEARCH.md', 'BENCHMARK_AUDIT.md', 'EXPERIMENTAL_PROGRAM.md',
           'CX_DIRECTION.md', 'ORAL_EXPERIMENTAL_PROGRAM.md', 'ANTIGRAVITY_STATUS.md'}


def kind(path):
    """Classify the *record*, never infer completion from the name of a protocol."""
    root = path.parts[0]
    name = path.name
    if root == MASTER:
        return 'Master section'
    if root in LEDGERS or root.startswith('RESEARCH_'):
        return 'Ledger'
    if root == 'notes' and path.suffix == '.md':
        if re.search(r'_(?:pre|design|plan)(?:_|\.|$)', name):
            return 'Protocol'
        return 'Study notes'
    if root == 'notes':
        return 'Output path'
    if root == 'directions' and path.suffix == '.tsv':
        return 'Run ledger'
    if root == 'directions' and path.suffix in {'.zip', '.pdf', '.html', '.json'}:
        return 'Paper file'
    if root == 'revisions' and path.suffix == '.tex':
        return 'Manuscript source'
    if root == 'demo' and path.suffix == '.md':
        return 'Evidence guide'
    if root == 'demo' and path.suffix in {'.csv', '.json', '.zip', '.html'}:
        return 'Output path'
    if root == 'prereg':
        return 'Protocol'
    if root == 'directions' and path.suffix == '.md':
        return 'Direction notes'
    if root == 'reviews' and path.suffix == '.md':
        return 'Review history'
    if root == 'research' and path.parts[1] == 'forecast':
        if path.suffix == '.md':
            return 'Protocol' if 'protocols' in path.parts else 'Study notes'
        if path.suffix in {'.py', '.sh'}:
            return 'Code path'
        return 'Run ledger' if name == 'runs.csv' else 'Output path'
    if root == 'results':
        if path.suffix == '.md':
            return 'Study notes'
        if name == 'jobs.csv':
            return 'Run ledger'
        return 'Output path'
    if root in {'src', 'jobs'} or (root in {'paper', 'demo', 'directions'} and path.suffix == '.py'):
        return 'Code path'
    if root == 'paper':
        if path.suffix == '.tex':
            return 'Table source' if 'tables' in path.parts else 'Manuscript source'
        if path.suffix == '.md' or path.as_posix() == 'paper/eplus/evidence_manifest.csv':
            return 'Evidence guide'
        if path.suffix in {'.csv', '.npz', '.json', '.zip', '.pdf'}:
            return 'Paper file'
    if root.startswith('PAPER_V') or root in {'PAPER_1_REVISION_HISTORY.md', 'EPLUS_HANDOFF.md'}:
        return 'Direction notes'


def parts(text, category):
    # Retain exact line spans and do not split a data table across records.
    lines = text.splitlines(keepends=True)
    starts = [0]
    if category in ('Ledger', 'Master section'):
        starts += [i for i, line in enumerate(lines) if i and re.match(r'^#{2,4} ', line)]
    if category == 'Run ledger':
        starts += list(range(101, len(lines), 100))
    if category == 'Manuscript source' and len(text) > 20000:
        starts += [i for i, line in enumerate(lines) if i and re.match(r'^\\(?:sub)*section', line)]
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        body = ''.join(lines[start:end])
        if category == 'Run ledger' and start:
            body = lines[0] + body
        yield start + 1, end, body


def collect(files):
    for path in sorted(files):
        category = kind(path)
        if not category:
            continue
        f = ROOT / path
        if not f.is_file() or f.is_symlink():
            raise ValueError(f'Cannot include {path}')
        if category in {'Output path', 'Code path', 'Paper file'}:
            yield [category, str(path), '', '', '']
            continue
        content = f.read_text(encoding='utf-8')
        for lo, hi, body in parts(content, category):
            heading = next((line.strip('# ') for line in body.splitlines()
                            if line.startswith('#') and line.strip('# ')), '')
            heading = re.sub(r'\[([^]]+)\]\([^)]+\)', r'\1', heading)
            yield [category, str(path), f'{lo}–{hi}', heading[:170], body]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def build():
    tracked = {Path(p) for p in git('ls-files', '-z').split('\0') if p}
    master = (ROOT / MASTER).read_text()
    # Only the authored master uses HTML rendering. All archived files are displayed as inert text.
    for ref in re.findall(r'\]\(([^)]+)\)', master):
        target = ref.split('#')[0]
        if target and not target.startswith('https://'):
            if not (ROOT / target).exists():
                raise ValueError(f'Broken link {target}')
            if Path(target) not in tracked and not any(Path(target) in p.parents for p in tracked):
                raise ValueError(f'Untracked link {target}')
    main = markdown.markdown(master, extensions=['tables', 'toc', 'fenced_code', 'sane_lists'])
    anchors = set(re.findall(r' id="([^"]+)"', main))
    for tag in re.findall(r'href="#([^"]+)"', main):
        if tag not in anchors:
            raise ValueError(f'Unresolved fragment {tag}')
    main = re.sub(r'href="(?!#|https://)', f'href="{PREFIX}', main)
    records = list(collect(tracked))
    order = ['Master section', 'Study notes', 'Ledger', 'Evidence guide', 'Table source',
             'Protocol', 'Manuscript source', 'Run ledger', 'Direction notes', 'Review history',
             'Output path', 'Code path', 'Paper file']
    records.sort(key=lambda record: order.index(record[0]))
    sources = Counter(c for path in tracked if (c := kind(path)))
    for path in tracked:
        if path.parts[0] == 'results' and not kind(path):
            raise AssertionError(path)
    payload = json.dumps(records, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
    template = (HERE / 'view.html').read_text()
    html = (template.replace('@@ROOT@@', PREFIX)
            .replace('@@SOURCE@@', hashlib.sha256(master.encode()).hexdigest()[:12])
            .replace('@@MASTER@@', main).replace('@@DATA@@', payload))
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(html)
    print(json.dumps(dict(sorted(sources.items()))))
    print(f'{sum(sources.values()):,} source files • {len(records):,} entries • {OUTPUT}')


if __name__ == '__main__':
    build()
