"""Weak collection priorities and repeated updates with the exact same examples."""

import argparse
import hashlib
from types import SimpleNamespace
from tiebench import hx, save_json, git_head_sha
from . import RUN
from .crosswork import verify_fit, train_path, SEEDS, READERS
from .dual import prepare, evaluate

ROOT = RUN / "history"
BLOCK = {"A": "A", "B": "B", "E": "equal", "R": "random"}
DOSE = {"p6": 6, "m6": -6, "p28": 28, "m28": -28}
SERIES = ("ABE", "BAE", "AAE", "BBE", "EEE")


def reassign(rows, amount, seed):
    """Change nested subsets of a balanced random tie rule. Four rows form a coupled pair."""
    assert len(rows) == 800 and abs(amount) <= 56
    groups = {0: [], 1: []}
    for i in range(0, len(rows), 4):
        r = rows[i : i + 4]
        assert all(x.uid.startswith("bird-" if k < 2 else "lcb-") for k, x in enumerate(r))
        assert len(set(len(x.valid) for x in r)) == 1
        if len(r[0].valid) == 2:
            a = int(r[0].credit[0])
            assert [x.credit[0] for x in r] == [a, a, 1 - a, 1 - a]
            groups[a].append(i)
    assert len(groups[0]) == len(groups[1]) == 56
    eligible = groups[int(amount < 0)]
    chosen = sorted(eligible, key=lambda i: hx(["conditional-dose", seed, i]))[: abs(amount)]
    for i in chosen:
        for x in rows[i : i + 4]:
            x.credit = x.credit[::-1]
    count = sum(rows[i].credit[0] for i in groups[0] + groups[1])
    assert count == 56 + amount
    for i in range(0, len(rows), 4):
        assert sum(x.credit[0] for x in rows[i : i + 4]) == 2
        for a, b in [(rows[i], rows[i + 1]), (rows[i + 2], rows[i + 3])]:
            assert a.uid.rsplit("-", 1)[0] == b.uid.rsplit("-", 1)[0]
            if len(a.valid) == 2:
                assert a.credit == b.credit
            else:
                assert a.credit == b.credit[::-1] and a.credit[a.valid[0]] == 1.0
    return dict(changes=amount, positive=int(count), flipped=hx(chosen))


def digest(model):
    value = hashlib.sha256()
    for k, p in sorted(model.named_parameters()):
        if p.requires_grad:
            value.update(k.encode())
            value.update(p.detach().cpu().float().numpy().tobytes())
    return value.hexdigest()


def restored(reader, arm, seed):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from .choice import load_reader

    path = train_path(reader, arm, seed) / "adapter"
    model, tok = load_reader(reader)
    model = PeftModel.from_pretrained(model, str(path), is_trainable=True)
    state = get_peft_model_state_dict(model)
    original = load_file(str(path / "adapter_model.safetensors"))
    assert original.keys() == state.keys()
    assert all(torch.equal(x.cpu().float(), original[k].float()) for k, x in state.items())
    assert any(p.requires_grad for p in model.parameters())
    return model, tok


def alignment(rows, fit, control):
    assert fit == control["fit"]
    stats = control["stats"]
    assert hx([r.uid for r in rows]) == stats["order"]
    assert hx([hx(r.prompt) for r in rows]) == stats["prompt_digest"]
    assert hx([r.valid for r in rows]) == stats["valid"]
    assert hx([r.credit for r in rows]) == stats["targets"]


def main(reader, plan, seed):
    from .choice import load_reader, train
    import torch

    continuation = plan in SERIES
    folder = ROOT / f"{reader}_{plan}_{seed}"
    assert not (folder / "complete.json").exists()
    origin = BLOCK[plan[0]] if continuation else "random"
    init, proof = verify_fit(reader, origin, seed)
    stages = []
    if continuation:
        model, tok = restored(reader, origin, seed)
        sequence = [plan[:2], plan]
    else:
        model, tok = load_reader(reader)
        sequence = [plan]
    for prefix in sequence:
        target = BLOCK[prefix[-1]] if continuation else origin
        args = SimpleNamespace(reader=reader, arm=target, seed=seed)
        control, _ = verify_fit(reader, target, seed)
        rows, bill = prepare(tok, args)
        alignment(rows, bill, control)
        change = None if continuation else reassign(rows, DOSE[plan], seed)
        print(prefix, reader, seed, change)
        model, stats = train(model, tok, rows, seed, continuation=continuation)
        end = digest(model)
        if continuation:
            assert stats["targets"] == control["stats"]["targets"]
            if stages:
                assert stats["init"] == stages[-1]["end"]
        else:
            assert stats["init"] == init["stats"]["init"]
        data, metadata = evaluate(model, tok, args)
        assert metadata == init["eval"]
        name = prefix + ".json"
        sha = save_json(folder / name, data, overwrite=True)
        stages.append(dict(prefix=prefix, sha=sha, end=end, stats=stats, change=change))
        print("finished", prefix, sha)
    save_json(
        folder / "complete.json",
        dict(
            reader=reader,
            plan=plan,
            seed=seed,
            source=proof,
            stages=stages,
            head=git_head_sha(),
            device=torch.cuda.get_device_name(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reader", choices=READERS)
    p.add_argument("plan", choices=(*DOSE, *SERIES))
    p.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    main(**vars(p.parse_args()))
