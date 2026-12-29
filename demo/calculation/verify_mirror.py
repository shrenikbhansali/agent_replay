"""Compare anonymous reflected-list training code to all training-assignment hashes."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from tiebench import model_path, load_json
from v4 import wild_bank, public_order_run
from transformers import AutoTokenizer
from public_release import PAPER


def verify(reader, replay=False):
    p = PAPER / ("selection.zip" if replay else "build/list-pilot.zip")
    with TemporaryDirectory() as tmp:
        with ZipFile(p) as z:
            assert all(Path(k).name == k for k in z.namelist())
            z.extractall(tmp)
        sys.path.insert(0, tmp)
        import mirror as anon
        import writer

        assert Path(writer.__file__).parent == Path(tmp)
        cache = writer.load_cache(wild_bank.LOCAL)
        tok = AutoTokenizer.from_pretrained(model_path(reader), local_files_only=True)
        for seed in writer.SEEDS:
            cfg = dict(seed=seed, reader=reader, arm="Reflect", limit=8192)
            seq, _, proof = anon.m.prepare(cfg, tok, cache)
            proof.pop("configuration")
            assert proof == writer.LOCK["seeds"][reader][str(seed)]["train"]
            pairs, summary = anon.paired(cfg, tok, cache, seq, proof)
            if replay:
                folder, _ = public_order_run.config(reader, "Reflect", seed)
                actual = load_json(folder / "complete.json")["train"]["contract"]
                assert summary == {k: actual[k] for k in summary}
            print(reader, seed, len(pairs), summary, flush=True)
            del seq, pairs


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("reader", choices=("o37", "qwen3"))
    parser.add_argument("--replay", action="store_true")
    verify(**vars(parser.parse_args()))
