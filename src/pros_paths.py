"""Locations and identifiers for study 52. No answers or accuracy data."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'external/prospective-v1'
PREFIX='The correct answer is'
FAMILIES={'olmo1':('olmo1s','olmo1d'),'olmo7':('olmo7s','olmo7d'),'zephyr':('zs','zd')}
TOKENS={'olmo1':'olmo','olmo7':'olmo','zephyr':'mistral'}
STAGES=['first','review','remainder']
SPLITS={'race-high':('race','high/test'),'race-middle':('race','middle/test'),
        'snli':('snli','plain_text/test'),'anli-r1':('anli','plain_text/test_r1'),
        'anli-r2':('anli','plain_text/test_r2'),'anli-r3':('anli','plain_text/test_r3'),
        'sciq':('sciq','data/test'),'csqa':('csqa','data/validation')}
SEED=402131


def identify(model):
    return next((family,pair.index(model)) for family,pair in FAMILIES.items() if model in pair)


def assets(label):
    return (DEST/(label+'.npz'),DEST/(label+'.json'))
