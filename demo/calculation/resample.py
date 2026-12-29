"""Optional check of the finite-simulation lower tails. Requires SciPy."""

from display_tail import brute, percentiles
from fixed_sample import measure
from evaluate import read


def run():
    brute()
    for m in ("o37", "qwen3"):
        for task in ("asdiv", "singleop", "svamp"):
            data = read(f"one-{m}-{task}")
            score = measure(data["prob"], ("forkF", "forkL"))["lower"] * 100
            assert score.shape[0] == 3, "This check needs the full three-fit supplement"
            for h in (0.04, 0.02):
                p = percentiles(score, h)
                print(m, task, h, p["low"]["range"], p["zero_cdf"], flush=True)


if __name__ == "__main__":
    run()
