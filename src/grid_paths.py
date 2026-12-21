from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
GRID=ROOT/'external/qa-grid-v1'
PREFIX='The correct answer is'
NAMES=['olmo'+n+s for n in '17' for s in ['s','d','']]
def shards(name):return 4 if name.startswith('olmo7') else 2
