"""Resolve the dual .training.gz and .gz filenames only. No changes to locked statistics."""

from common import D
import evaluate, sys


class Outcomes:
    def __truediv__(self, name):
        return D / name

    def glob(self, pattern):
        return (p for p in D.glob(pattern) if not p.name.endswith(".training.gz"))


if __name__ == "__main__":
    evaluate.D = Outcomes()
    evaluate.evaluate(sys.argv[1])
