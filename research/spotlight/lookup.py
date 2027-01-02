"""Read small excerpts from Reading.zip. No dependencies or network access."""
import argparse
import csv
import io
from pathlib import Path
import zipfile

NAMES = {'results': 'PAPER_1_MASTER_RESULTS.md', 'history': 'PAPER_1_REVISION_HISTORY.md',
         'claude': 'reviews/v4/extensions/training/claude-initial.md',
         'codex': 'reviews/v4/extensions/training/codex-initial.md',
         'b1': 'research/forecast/reports/decision.md'}


def run(archive, args):
    def read(name):
        return archive.read(name).decode('utf-8-sig')

    def table(name):
        return csv.DictReader(io.StringIO(read(name)))

    def block(name, first, count):
        lines = read(name).splitlines()
        selected = lines[first-1:first-1+count]
        print(name, f'from line {first} of {len(lines)}')
        return '\n'.join(f'{i}  {line}' for i, line in enumerate(selected, first))

    command, key, start, count = args
    if start < 1 or count < 1:
        raise SystemExit('Line and page numbers start at 1.')
    if command == 'page':
        path = f'pages/{int(key):02d}/{start:03d}.txt'
        print(path)
        return read(path)
    if command == 'read':
        return block(NAMES.get(key, key), start, count)
    if command == 'sections':
        return '\n'.join(f"{s['start']}–{s['end']}   {s['heading']}" for s in table('SECTIONS.csv')
                         if s['path'] == NAMES.get(key, key))
    if command == 'drafts':
        return '\n'.join(f"{d['id']}  {d['pages']}pp  {d['version']}  {d['title']}"
                         for d in table('DRAFTS.csv') if key.lower() in str(d).lower())
    if command == 'files':
        return '\n'.join(d['path']+'  ['+d['bundle']+']' for d in table('INVENTORY.csv')
                         if key.lower() in d['path'].lower())
    if command == 'find':
        terms = key.lower().split()
        hits = []
        # Search reports first. Skip duplicate draft renderings unless requested via page.
        paths = list(NAMES.values()) + sorted(archive.namelist())
        for name in dict.fromkeys(paths):
            if not name.endswith(('.md', '.tex')):
                continue
            for n, line in enumerate(read(name).splitlines(), 1):
                if all(t in line.lower() for t in terms):
                    hits.append(f'{name}:{n}  {line[:210]}')
                    if len(hits) == 15:
                        return '\n'.join(hits) + '\nFirst 15 matches. Narrow the search to see others.'
        return '\n'.join(hits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['page', 'read', 'sections', 'drafts', 'files', 'find'])
    parser.add_argument('key', help='draft number, alias, exact path, or search string')
    parser.add_argument('first', type=int, nargs='?', default=1, help='page or first line')
    parser.add_argument('count', type=int, nargs='?', default=12, help='lines to show for read')
    args = parser.parse_args()
    with zipfile.ZipFile(Path(__file__).with_name('Reading.zip')) as z:
        try:
            answer = run(z, (args.command, args.key, args.first, args.count))
        except (KeyError, ValueError) as error:
            raise SystemExit(str(error))
    limit = 7500 if args.command == 'page' else 4200
    print(answer[:limit] or 'No match. Try files or sections.')
    if len(answer) > limit:
        print('[Excerpt capped. Use a later line or open the indicated member directly.]')
