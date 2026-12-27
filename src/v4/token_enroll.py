"""Pre-fit record of training token budgets for each design and seed."""

from itertools import product
from tiebench import model_path, save_json
from . import REPORT
from . import token_design as d


def main():
    from transformers import AutoTokenizer

    estimates = {}
    for r in d.READERS:
        tok = AutoTokenizer.from_pretrained(model_path(r), local_files_only=True)
        for mode, seed in product(d.SPLITS, d.SEEDS):
            name = f"{mode}_{r}_{seed}"
            _, cfg = d.station(mode, r, "forkF", seed)
            _, stats = d.training(cfg, tok)
            estimates[name] = dict(identifiers=cfg, contract=stats)
            print(
                name,
                stats["touched"]["fork"],
                stats["total_answers"],
                round(stats["percent"]["fork"], 3),
                flush=True,
            )
    save_json(REPORT / "token" / "enrollment.json", estimates, overwrite=True)


if __name__ == "__main__":
    main()
