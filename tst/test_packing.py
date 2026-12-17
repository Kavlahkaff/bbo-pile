"""Packed blocks: whole runs, the same outputs as each run alone, and a loss only where it belongs."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("litgpt")
pytest.importorskip("sentencepiece")

from litgpt.config import Config
from litgpt.model import GPT

from generate_training_data.compile_traces import lines_of
from open_optformer.training.packing import PackedGPT, count_actions, mask_targets, pack, runs_of
from tst_tokenizer import make_tokenizer  # noqa: E402  (tst/tst_tokenizer.py)

PAD, BLOCK = 2, 1025


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Lines of some runs with their prefix lines, the tokenizer, and the packed blocks."""
    r, lines = np.random.default_rng(0), []
    for j in range(12):
        n = int(r.integers(5, 11))
        t = {"fid": f"rosen-{j}", "seed": 0, "split": "train", "opt": "NM", "family": "rosen", "n_init": n,
             "k": r.integers(0, 1000, (50, 2)).tolist(), "y": (10.0 ** -r.uniform(0, 7, 50)).tolist()}
        lines += lines_of(t, SimpleNamespace(marker=True, include_init_prefix=True, n_prefixes=2, seed=0))
    r.shuffle(lines)
    d = tmp_path_factory.mktemp("tok")
    tok = make_tokenizer(d, lines)
    ids = [torch.tensor(tok.encode(x)) for x in lines]
    blocks = [torch.nn.functional.pad(torch.cat(b), (0, BLOCK - sum(map(len, b))), value=PAD) for b in pack(ids, BLOCK)]
    one = lambda s: [i for i in tok.encode(s) if tok.id_to_piece(i) != "\u2581"][0]
    return SimpleNamespace(lines=lines, ids=ids, B=torch.stack(blocks), dir=d, tok=tok, start=tok.encode("search-space")[0],
                           bar=one("|"), init=one("INIT"), comma=one(","))


def split(block, start):
    at = (block == start).nonzero()[:, 0].tolist() + [len(block)]
    return [block[a:b][block[a:b] != PAD] for a, b in zip(at, at[1:])]


def test_every_line_once_and_little_padding(data):
    got = sorted(tuple(x.tolist()) for b in data.B for x in split(b, data.start))
    assert got == sorted(tuple(x.tolist()) for x in data.ids)
    many = list(pack([x for _ in range(40) for x in data.ids], BLOCK))
    assert sum(len(x) for b in many for x in b) / (len(many) * BLOCK) > 0.95
    with pytest.raises(ValueError):
        list(pack([list(range(BLOCK + 1))], BLOCK))


def test_run_in_a_block_gives_the_output_of_the_run_alone(data):
    cfg = Config(n_layer=3, n_embd=64, n_head=4, n_query_groups=2, head_size=16, intermediate_size=96, padded_vocab_size=1047, block_size=1024,
                 bias=False, norm_class_name="RMSNorm", mlp_class_name="LLaMAMLP", norm_qk=True, rotary_percentage=1.0)
    torch.manual_seed(0)
    packed, plain = PackedGPT(cfg).double().eval(), GPT(cfg).double().eval()
    packed.start_id = data.start
    plain.load_state_dict(packed.state_dict())                          # same checkpoint format
    X = data.B[:2, :-1]
    with torch.no_grad():
        out = packed(X)
        for b, o in zip(X, out):
            run, _ = runs_of(b[None], data.start)
            assert run.max() >= 3
            for n in range(1, int(run.max()) + 1):
                at = (run[0] == n) & (b != PAD)
                assert torch.allclose(o[at], plain(b[at][None])[0], atol=1e-9)
        assert not torch.allclose(out, plain(X), atol=1e-3)            # without the mask the runs do influence each other


@pytest.mark.parametrize("prefix_loss", ["all", "last"])
def test_targets_equal_those_of_each_run_alone(data, prefix_loss):
    X, Y = data.B[:, :-1], data.B[:, 1:]
    kw = {"pad_token_id": PAD, "mask_until_id": data.init, "bar_id": data.bar}
    M = mask_targets(X, Y, start_id=data.start, prefix_loss=prefix_loss, **kw)
    kinds = set()
    for b, m in zip(data.B, M):
        at = 0
        for x in split(b, data.start):
            full = int(x[-1]) == data.bar
            want = x[1:].clone()
            first = int((x == data.init).nonzero()[0])                  # the loss starts with the token after INIT
            if prefix_loss == "last" and not full:
                first = len(x) - 4                                      # k0 , k1 are the last three tokens
            want[:first] = -100
            assert m[at:at + len(x) - 1].tolist() == want.tolist()
            if at + len(x) - 1 < len(m):
                assert m[at + len(x) - 1] == -100                       # no loss across the border or on padding
            at += len(x)
            kinds.add(full)
        assert (m[at - 1:] == -100).all()
    assert kinds == {True, False}
    n = int(count_actions(X, M, data.bar, data.init))
    per_line = [int((x == data.bar).sum()) - int((x[:int((x == data.init).nonzero()[0])] == data.bar).sum()) + (0 if x[-1] == data.bar else 1)
                for x in data.ids]                                      # points after the initial design
    if prefix_loss == "all":
        assert n == sum(per_line)
    else:
        assert n == sum(p if x[-1] == data.bar else 1 for p, x in zip(per_line, data.ids))


def test_preprocess_and_data_module(data, tmp_path):
    pytest.importorskip("litdata")
    from generate_training_data import preprocess_data
    from litgpt.tokenizer import Tokenizer
    from open_optformer.training.syne_tune_data import SyneTuneData
    for s in ("train", "valid"):
        (tmp_path / f"{s}.txt").write_text("\n".join(data.lines) + "\n")
    tok = Tokenizer(data.dir)
    blocks = torch.stack(list(preprocess_data.indexing_packed(data.lines, tok, BLOCK, PAD)))
    got = sorted(tuple(x.tolist()) for b in blocks for x in split(b, data.start))
    assert got == sorted(tuple(x.tolist()) for x in data.ids)
    d = SyneTuneData(data_path=tmp_path, pad_token_id=PAD, mask_until_token="INIT", packed=True, prefix_loss="last")
    d.connect(tokenizer=tok, batch_size=2, max_seq_length=1024)
    assert d.masking() == {"pad_token_id": PAD, "mask_until_id": data.init, "start_id": data.start, "bar_id": data.bar, "prefix_loss": "last"}
