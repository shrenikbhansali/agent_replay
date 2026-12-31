"""Seal grade-free batch plans for the complete evidence cross."""
import os
from pathlib import Path
from rank2 import hotpot_score as hs


def main():
    assert __debug__
    plans = {}
    for tag in hs.e.TAGS:
        x, z, plan, sched, samples = hs.setup(tag)
        assert hs.sha(hs.e.target(tag)) == plan['encoded'] and plan['tag'] == tag
        assert set(samples) == set(hs.e.SUITES)
        print(tag, plan['tokens'], plan['blocks'], plan['batches'], flush=True)
        plans[tag] = plan
        del x, sched
    rec = dict(job=os.environ['SLURM_JOB_ID'], plans=plans, code=hs.sha(Path(__file__)))
    hs.atomic(hs.e.enroll.s.prev.private() / 'rank2_hotpot_schedule.json', rec)
    print('PASS', sorted(plans))


if __name__ == '__main__':
    main()
