"""Intersect the certified sets in V9 Appendix K, using its four-panel masks."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from runpy import run_path

def main():
    assert __debug__
    source = Path(__file__).resolve().parents[3]/'paper/ranking-proof/spacing.py'
    # spacing.py verifies the archived table and dual hashes, model order,
    # coverage, full-data winners and strict/above-band counts before use.
    with redirect_stdout(StringIO()):
        checked = run_path(str(source))
    strict,robust,measured = (checked[k] for k in ('total','strong','resolved'))
    assert all(robust[k] <= strict[k] & measured for k in strict)
    missed = measured - strict['powers']
    assert len(missed)==16 and missed <= strict['uniform'] & strict['exchange']
    assert missed=={(tag,k) for tag in ('h6','h7') for k in (21,22,23,25,26,27,28,29)}
    assert missed <= robust['uniform'] and len(missed & robust['exchange'])==7
    assert robust['powers'] < robust['exchange'] < robust['uniform']
    print('Measured leads > band but no strict Powers certificate:',len(missed))
    for k in strict:
        print(k, 'strict',len(strict[k]), 'strict among measured > band',
              len(strict[k]&measured),'guaranteed > band',len(robust[k]),
              'guaranteed > band among 16',len(missed&robust[k]))
    print('Within those 16, by panel and budget')
    for case in sorted(missed):
        print(*case,*(k for k in robust if case in robust[k]))
    print('Among all 80, stronger decision gains and losses')
    for grid in ['uniform','exchange']:
        print(grid,'vs powers',len(robust[grid]-robust['powers']),len(robust['powers']-robust[grid]))
    print('uniform vs exchange',len(robust['uniform']-robust['exchange']),len(robust['exchange']-robust['uniform']))

if __name__=='__main__':
    main()
