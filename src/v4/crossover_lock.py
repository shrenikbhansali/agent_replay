"""Freeze existing writer adapters before measuring performance without proposals on transfer."""

from itertools import product
from tiebench import sha256_file, save_json, load_json, hx, model_path
from . import ARCHIVE, REPORT, RUN, ROOT
from .published import PATH
from .apps_data import MANIFEST
from .forecast import prior_run
from .transport import FILE, PAIR
from .sql_runs import DIGEST

PROTOCOL = ROOT / "prereg/v4_crossover.md"
PRE = "f63a729c2b66624b17024a30407245d15924f911d662bff81cb84a2134ce2106"
LOCK = REPORT / "crossover_lock.json"
FOLDER = RUN / "crossover"
PY_PAIR = ("o37", "o332", "phi14")
ARMS = ("first", "last", "equal", "base")
MODELS = ("qwen3", "o37")
SPLITS = {"sql": ("bird", "spider"), "python": ("apps",)}
SEEDS = {"sql": 132001, "python": 131701}


def key(mode, reader, arm, rep):
    assert mode in SEEDS and reader in MODELS and arm in ARMS and rep in (1, 2, 3)
    assert arm != "base" or rep == 1
    return f"{mode}_{reader}_{arm}_{rep}"


def locations(mode, reader, arm, rep):
    seed = SEEDS[mode] + rep - 1
    if mode == "sql":
        return prior_run("bird", reader, arm, seed)
    src = ARCHIVE / "runs/oral/e82_lcb_upgrade"
    name = f"lcb_in_domain_{reader}_{arm}_s{seed}"
    return src / (name + "__dev"), src / name / "adapter"


def anchor(mode, reader, arm, rep):
    folder, adapter = locations(mode, reader, arm, rep)
    cert = load_json(folder / "checked.json")
    assert cert["verified"] and cert["run_id"] == folder.name
    meta = load_json(folder / "complete.json")
    assert meta["scores_sha256"] == cert["scores_sha256"]
    assert (reader, arm, SEEDS[mode] + rep - 1) == (meta["reader"], meta["arm"], meta["seed"])
    if mode == "python":
        assert meta["eval_split"] == "dev"
    out = dict(
        archive=sha256_file(folder / "complete.json"),
        checked=sha256_file(folder / "checked.json"),
        model=sha256_file(model_path(reader) / "config.json"),
        seed=meta["seed"],
    )
    if arm != "base":
        st = meta["train_stats"]
        out["fit"] = hx(
            [
                st[k]
                for k in (
                    "init_adapter_digest",
                    "prompt_sequence_digest",
                    "single_winner_digest",
                    "target_multiset_digest",
                    "n_steps",
                )
            ]
        )
        out["adapter"] = sha256_file(adapter / "adapter_model.safetensors")
        out["lora"] = sha256_file(adapter / "adapter_config.json")
    if mode == "sql":
        source = load_json(FILE)["runs"][f"{reader}_{arm}"][str(meta["seed"])]["source"]
        assert out.get("adapter") == source.get("adapter")
    return out


def origins():
    assert sha256_file(FILE) == DIGEST and sha256_file(PROTOCOL) == PRE
    return dict(
        plan=PRE,
        sql_public_digest=sha256_file(PATH / "public.json"),
        proposal_digest=sha256_file(PATH / "proposals.json"),
        apps=sha256_file(MANIFEST),
        transport=DIGEST,
        pairs={"sql": list(PAIR), "python": list(PY_PAIR)},
    )


def freeze():
    records = {}
    for mode, reader, rep in product(SEEDS, MODELS, (1, 2, 3)):
        for arm in ARMS:
            if arm == "base" and rep > 1:
                continue
            name = key(mode, reader, arm, rep)
            records[name] = anchor(mode, reader, arm, rep)
            if arm == "last":
                assert records[key(mode, reader, "first", rep)]["fit"] == records[name]["fit"]
    print("frozen", len(records), save_json(LOCK, dict(inputs=origins(), writers=records)))


if __name__ == "__main__":
    freeze()
