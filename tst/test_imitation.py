"""GP imitation variants: extra teacher data, the lines of each variant, loss flags, branches, the scratchpad and the
distribution test of the diagnosis."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from datagen import augment_gp
from datagen.functions import seed_of
from datagen.generate import BASE, run_function
from datagen.optimizers import Q
from generate_training_data import compile_traces
from evaluation.prompt import SCRATCH_CLOSE, SCRATCH_OPEN

ALL = ["--shuffle_prefixes", "3", "--k_samples", "8", "--scratch", "--dart"]
PREFIX = ["--marker", "--include_init_prefix", "--n_prefixes", "2", "--workers", "1"]
NOTE = re.compile(re.escape(SCRATCH_OPEN) + r"(\d+),(\d+)" + re.escape(SCRATCH_CLOSE))


def export(d, name, extra):
    compile_traces.main(["--corpus", str(d / "corpus"), "--output_path", str(d / name)] + PREFIX + extra)
    return (d / name / "train.txt").read_text().splitlines()


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("imit")
    (d / "corpus").mkdir()
    lines = []
    for fam in ("gp", "rosen"):
        for j in (1000, 1001):
            lines += run_function((fam, BASE + j, "train", None, True, False, "short"))[1]
    (d / "corpus" / "traj_00000.jsonl").write_text("\n".join(lines) + "\n")
    augment_gp.main(["--corpus", str(d / "corpus"), "--out", str(d / "extras"), "--workers", "1"])
    out = {name: export(d, name, extra + (["--gp_extras", str(d / "extras")] if extra else []))
           for name, extra in (("base", []), ("imit", ALL), ("shuf", ALL[:2]), ("ksamp", ALL[2:4]), ("dart", ["--dart"]))}
    return SimpleNamespace(dir=d, runs=[json.loads(l) for l in lines], lines=lines,
                           extras=[json.loads(l) for l in open(d / "extras" / "extras_00000.jsonl")], **out)


def parse(line):
    """Line -> tag, history points, their scratchpads {position: codes}, target (or None), its scratchpad, json."""
    text, _, meta = line.partition("\t")
    tag = text.split("algorithm:")[1].split(",")[0]
    hist = text.split("history:")[1].replace("INIT", "")
    parts = hist.split("|")
    pts, notes = [], {}
    for i, p in enumerate(parts[:-1]):
        m = NOTE.match(p)
        if m:
            notes[i] = [int(m.group(1)), int(m.group(2))]
            p = p[m.end():]
        pts.append(tuple(map(int, p.split("*")[0].split(","))))
    last, pad = parts[-1], None
    m = NOTE.match(last)
    if m:
        pad, last = [int(m.group(1)), int(m.group(2))], last[m.end():]
    return tag, pts, notes, (tuple(map(int, last.split(","))) if last else None), pad, (json.loads(meta) if meta else {})


def strip(line):
    return NOTE.sub("", line.split("\t")[0])


def test_extras_reproduce_the_teacher(corpus):
    gp_runs = [t for t in corpus.runs if t["opt"] == "GP"]
    alts = [r for r in corpus.extras if r["kind"] == "alts"]
    assert len(alts) == len(gp_runs) and not any(r["bad"] for r in alts)
    for r in alts:
        t = next(t for t in gp_runs if (t["fid"], t["seed"]) == (r["fid"], r["seed"]))
        n0 = t["n_init"]
        assert len(r["ls"]) == 50 - n0 and all(0 <= c < Q for l in r["ls"] for c in l)
        want = set(compile_traces.prefix_steps(t, True, 2, 0)) | set(compile_traces.shuffle_steps(t, 3, 0))
        assert set(map(int, r["steps"])) == want and all(v["check"] and len(v["alts"]) == 7 for v in r["steps"].values())
        assert set(map(int, r["shuffled"])) == set(compile_traces.shuffle_steps(t, 3, 0))
        for m, codes in r["shuffled"].items():
            assert len(codes) == int(m) - n0
            if int(m) > n0:                                  # the first fit sees the same points (the initial design) in any order
                assert codes[0] == r["ls"][0]
    dart = [r for r in corpus.extras if r["kind"] == "dart"]
    assert len(dart) == len([t for t in gp_runs if t["seed"] == 0])
    for r in dart:
        t = next(t for t in gp_runs if (t["fid"], t["seed"]) == (r["fid"], 0))
        assert len(r["k"]) == 50 and r["k"][:r["n_init"]] == t["k"][:t["n_init"]] and r["k"] != t["k"] and len(r["ls"]) == 50 - r["n_init"]
        assert r["noloss"] and min(r["noloss"]) >= r["n_init"] and not set(map(int, r["steps"])) & set(r["noloss"])
        assert all(v["check"] for v in r["steps"].values())
        m = next(m for m in range(r["n_init"], 50) if m not in r["noloss"])            # a point of the teacher
        gp, _ = augment_gp.fit(np.array(r["k"][:m]) / (Q - 1), r["y"][:m])
        own = augment_gp.propose(gp, "short", seed_of(augment_gp.key_of(t) + "|dart", m))
        assert np.allclose(own * (Q - 1), r["k"][m])


def test_extras_are_not_published_when_the_refit_differs(tmp_path, corpus):
    bad = [json.loads(l) for l in corpus.lines]
    for t in bad:
        if t["opt"] == "GP":
            t["k"] = t["k"][:t["n_init"]] + [[(a + 37) % Q, b] for a, b in t["k"][t["n_init"]:]]    # not the teacher's points
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "traj_00000.jsonl").write_text("\n".join(map(json.dumps, bad)) + "\n")
    with pytest.raises(SystemExit):
        augment_gp.main(["--corpus", str(tmp_path / "corpus"), "--out", str(tmp_path / "x"), "--workers", "1", "--p_mistake", "0"])
    assert not list((tmp_path / "x").glob("extras_*"))


def test_export_refuses_extras_of_other_prefix_settings(corpus, tmp_path):
    with pytest.raises(SystemExit):
        compile_traces.main(["--corpus", str(corpus.dir / "corpus"), "--output_path", str(tmp_path / "e"), "--marker",
                             "--include_init_prefix", "--n_prefixes", "3", "--k_samples", "8", "--gp_extras", str(corpus.dir / "extras")])
    with pytest.raises(SystemExit):
        compile_traces.main(["--corpus", str(corpus.dir / "corpus"), "--output_path", str(tmp_path / "e2"), "--marker",
                             "--include_init_prefix", "--n_prefixes", "2", "--shuffle_prefixes", "2", "--scratch",
                             "--gp_extras", str(corpus.dir / "extras")])


def test_every_variant_is_the_base_plus_lines_of_tag_gp(corpus):
    from collections import Counter
    base = Counter(corpus.base)
    dart = [[tuple(p) for p in r["k"]] for r in corpus.extras if r["kind"] == "dart"]
    for name in ("imit", "shuf", "ksamp", "dart"):
        lines = getattr(corpus, name)
        assert sorted(l for l in lines if parse(l)[0] != "GP") == sorted(l for l in base if parse(l)[0] != "GP")   # BEST etc. as in the base
        shuffled = [l for l in lines if parse(l)[5].get("loss") == "last"]
        rest = Counter(strip(l) for l in lines if l not in shuffled)
        assert not base - rest, name                       # without scratchpads and json, every base line is there
        for l in rest - base:                              # and the others are lines of the runs with mistakes
            tag, pts, _, target, _, _ = parse(l)
            assert tag == "GP" and any(r[:len(pts)] == pts for r in dart), name
        assert all(parse(l)[0] == "GP" for l in shuffled)
        assert bool(shuffled) == (name in ("imit", "shuf")) and bool(rest - base) == (name in ("imit", "dart"))
    assert not any("\t" in l or SCRATCH_OPEN in l for l in base)


def test_lines_of_the_combined_variant(corpus):
    gp = {(t["fid"], t["seed"]): t for t in corpus.runs if t["opt"] == "GP"}
    alts = {(r["fid"], r["seed"]): r for r in corpus.extras if r["kind"] == "alts"}
    dart = {r["fid"]: r for r in corpus.extras if r["kind"] == "dart"}
    kinds = set()
    for l in corpus.imit:
        tag, pts, notes, target, pad, meta = parse(l)
        scratch = bool(notes) or pad is not None
        if tag != "GP" or len(pts) < 11:
            assert not scratch or tag == "GP"
            continue
        if "noloss" in meta:                                                # a run with mistakes
            r = next(r for r in dart.values() if [tuple(p) for p in r["k"][:len(pts)]] == pts)
            assert all(notes[t] == r["ls"][t - r["n_init"]] for t in range(r["n_init"], len(pts)))
            if target is not None:
                assert len(pts) not in r["noloss"] and pad == r["ls"][len(pts) - r["n_init"]]
                assert meta.get("branches") == r["steps"][str(len(pts))]["alts"]
            kinds.add("dart")
        elif meta.get("loss") == "last":                                     # shuffled: the same points before the same target
            t = next(t for t in gp.values() if tuple(t["k"][len(pts)]) == target and sorted(map(tuple, t["k"][:len(pts)])) == sorted(pts))
            n0, x = t["n_init"], alts[(t["fid"], t["seed"])]
            assert sorted(pts[:n0]) == sorted(map(tuple, t["k"][:n0]))
            assert [notes[i] for i in range(n0, len(pts))] == x["shuffled"][str(len(pts))]
            assert pad == x["ls"][len(pts) - n0] and meta["branches"] == x["steps"][str(len(pts))]["alts"]
            kinds.add("shuffled")
        else:          # a run of the corpus, or a run with mistakes before its first one: every proposal has its scratchpad
            cands = [(t, alts[(t["fid"], t["seed"])]) for t in gp.values() if [tuple(p) for p in t["k"][:len(pts)]] == pts]
            cands += [(r, r) for r in dart.values() if [tuple(p) for p in r["k"][:len(pts)]] == pts]

            def fits(t, x):
                n0 = t["n_init"]
                ok = sorted(notes) == list(range(n0, len(pts))) and all(notes[i] == x["ls"][i - n0] for i in notes)
                if target is not None:
                    ok &= tuple(t["k"][len(pts)]) == target and pad == x["ls"][len(pts) - n0]
                    st = x["steps"].get(str(len(pts)))
                    ok &= st is not None and meta.get("branches") == st["alts"]
                return ok
            assert any(fits(t, x) for t, x in cands)
            kinds.add("prefix" if target is not None else "full")
    assert kinds == {"dart", "shuffled", "prefix", "full"}
    assert not any("noloss" in parse(l)[5] and parse(l)[5]["noloss"] == [] for l in corpus.imit + corpus.dart)


torch = pytest.importorskip("torch")
pytest.importorskip("litgpt")


@pytest.fixture(scope="module")
def tok(corpus):
    from tst_tokenizer import make_tokenizer
    from litgpt.tokenizer import Tokenizer
    from generate_training_data.preprocess_data import special_ids
    sp = make_tokenizer(corpus.dir, [l.split("\t")[0] for l in corpus.imit])
    t = Tokenizer(corpus.dir)
    one = lambda s: [i for i in sp.encode(s) if sp.id_to_piece(i) != "\u2581"][0]
    return SimpleNamespace(t=t, sp=sp, ids=special_ids(t), start=sp.encode("search-space")[0], init=one("INIT"),
                           bar=one("|"), open=one(SCRATCH_OPEN), close=one(SCRATCH_CLOSE))


def flagged(tok, line):
    from open_optformer.training.packing import flag_line, parse_line
    text, meta = parse_line(line)
    return torch.tensor(flag_line(tok.t.encode(text).tolist(), meta, tok.ids)), meta


def masked(tok, line):
    from open_optformer.training.packing import mask_targets, split_flags
    raw, meta = flagged(tok, line)
    ids, flags = split_flags(raw[None])
    X, Y = ids[:, :-1], ids[:, 1:]
    return ids[0], X, mask_targets(X, Y, mask_until_id=tok.init, start_id=tok.start, bar_id=tok.bar, flags=flags[:, 1:])[0], meta, flags[0]


def test_loss_flags(corpus, tok):
    from open_optformer.training.packing import count_actions
    lines = corpus.imit + corpus.dart
    line = next(l for l in lines if '"loss":"last"' in l)
    ids, X, M, meta, _ = masked(tok, line)
    n = len(tok.t.encode(line.split("\t")[0]))
    kept = M[:n - 1][M[:n - 1] != -100].tolist()
    assert len(kept) == 3 + 5 * (SCRATCH_OPEN in line.split("\t")[0].split("|")[-1])     # (scratchpad +) k0 , k1 of the target
    assert int(count_actions(X[:, :n - 1], M[None, :n - 1], tok.bar, tok.init, tok.close, tok.open)) == 1
    # a mistake: its k0 follows the separator before it, which is INIT for the first proposal
    dl = [l for l in lines if '"noloss"' in l]
    hit_init = False
    for line in dl:
        ids, X, M, meta, _ = masked(tok, line)
        bars = [j for j, x in enumerate(ids.tolist()) if x == tok.bar]
        for t in meta["noloss"]:
            sep = bars[t - 1] + 1 if ids[bars[t - 1] + 1] == tok.init else bars[t - 1]
            hit_init |= ids[sep] == tok.init
            assert M[sep] == -100 and (M[sep + 1:bars[t]] == -100).all()          # no loss on any token of the mistake
            nxt = bars[t]                                                      # the point after it keeps its loss
            if t + 1 not in meta["noloss"] and nxt + 1 < len(M) and ids[nxt + 1] != tok.open:
                assert M[nxt] != -100
    assert dl
    # branches: 7 more first coordinates, the first token of each branch is no target
    line = next(l for l in corpus.ksamp if '"branches"' in l)
    raw, _ = flagged(tok, line)
    ids, X, M, meta, flags = masked(tok, line)
    n = len(tok.t.encode(line.split("\t")[0]))
    assert (flags[n:] != 0).all() and len(raw) == n + 4 * 7 and M[n - 1:].view(-1, 4)[:, 0].tolist() == [-100] * 7
    assert int(count_actions(X, M[None], tok.bar, tok.init, tok.close, tok.open)) == \
        int(count_actions(X[:, :n - 1], M[None, :n - 1], tok.bar, tok.init, tok.close, tok.open)) + 7


def test_a_mistake_right_after_the_initial_design_is_masked(tok):
    from open_optformer.training.packing import mask_targets, split_flags
    from evaluation.prompt import make_history
    from open_optformer.training.packing import flag_line
    k = [[i * 10, i * 20] for i in range(8)]
    text = make_history("GP", k, [float(8 - i) for i in range(8)], 5).get_prompt()
    ids = tok.t.encode(text).tolist()
    raw = torch.tensor(flag_line(ids, {"noloss": [5]}, tok.ids))[None]
    i, f = split_flags(raw)
    M = mask_targets(i[:, :-1], i[:, 1:], mask_until_id=tok.init, start_id=tok.start, bar_id=tok.bar, flags=f[:, 1:])[0]
    at = ids.index(tok.init)
    assert M[at] == -100 and i[0, at + 1] == tok.ids["numbers"][50]           # the k0 of point 5 follows INIT: no loss
    bars = [j for j, x in enumerate(ids) if x == tok.bar]
    assert M[bars[5]] != -100                                                   # point 6 keeps its loss


def test_branches_compute_the_last_point(corpus, tok):
    from litgpt.config import Config
    from litgpt.model import GPT
    from open_optformer.training.packing import PackedGPT, split_flags
    cfg = Config(n_layer=2, n_embd=32, n_head=4, n_query_groups=2, head_size=8, intermediate_size=48, padded_vocab_size=1047,
                 block_size=2048, bias=False, norm_class_name="RMSNorm", mlp_class_name="LLaMAMLP", norm_qk=True, rotary_percentage=1.0)
    torch.manual_seed(0)
    packed, plain = PackedGPT(cfg).double().eval(), GPT(cfg).double().eval()
    plain.load_state_dict(packed.state_dict())
    packed.start_id = tok.start
    lines = [l for l in corpus.imit if '"branches"' in l][:2] + [corpus.base[0]]
    raws = [flagged(tok, l)[0] for l in lines]
    ids, flags = split_flags(torch.cat(raws + [torch.full((7,), 2)])[None])   # padding at the end of the block
    with torch.no_grad():
        out = packed(ids, flags)[0]
        at = 0
        for line, raw in zip(lines, raws):
            n = len(tok.t.encode(line.split("\t")[0]))
            trunk = raw[:n] % 4096
            assert torch.allclose(out[at:at + n], plain(trunk[None])[0], atol=1e-9)
            for b in range((len(raw) - n) // 4):
                br = raw[n + 4 * b:n + 4 * b + 4] % 4096
                alone = plain(torch.cat([trunk[:n - 4], br])[None])[0, n - 4:]
                assert torch.allclose(out[at + n + 4 * b:at + n + 4 * b + 4], alone, atol=1e-9)
            at += len(raw)


def test_student_writes_the_scratchpad():
    from evaluation.rollout import Student
    s = SimpleNamespace(scratch=True, open=-1, close=-2, comma=-3, numbers=torch.arange(1000) + 5000)
    calls = []

    def sample(ids, rows):
        calls.append([ids[j][-1] for j in rows])
        return [7 + len(calls)] * len(rows)
    out, codes = Student.with_scratch(s, [[1], [2]], ["GP", "NM"], sample)
    assert out == [[1, -1, 5008, -3, 5009, -2], [2]] and calls == [[-1], [-3]] and codes == [[8, 9], None]


def test_distribution_scores():
    from evaluation import diagnose_gp as dg
    T = [[505, 505]] * 64                                       # the teacher always lands in tile (50, 50)
    tile = 50 * 100 + 50
    rest = 10_000 - 1
    # A: 0.5 on the teacher's tile, 0.5 spread over every other tile (5e-5 each: kept)
    A = {"draws": [[505, 505]] * 16 + [[5, 5]] * 16, "tiles": {"i": [tile] + [t for t in range(10_000) if t != tile],
                                                               "p": [0.5] + [0.5 / rest] * rest, "rest": 0.0}}
    # B: 0.9 on the teacher's tile, 0.1 on a neighbour
    B = {"draws": [[505, 505]] * 29 + [[515, 505]] * 3, "tiles": {"i": [tile, tile + 100], "p": [0.9, 0.1], "rest": 0.0}}
    a, b = dg.distribution(A, T), dg.distribution(B, T)
    assert b["ce"] < a["ce"] and np.isclose(a["ce"], np.log(2)) and np.isclose(b["ce"], -np.log(0.9))
    assert b["tv10"] < a["tv10"] and a["floor10"] == b["floor10"] == 0
    # a teacher draw in a tile that was not stored costs its share of the rest, not a fixed floor
    C = {"draws": [[505, 505]] * 32, "tiles": {"i": [tile + 1], "p": [0.9], "rest": 0.1}}
    assert np.isclose(dg.distribution(C, T)["ce"], -np.log(0.1 / (10_000 - 1)))


def test_report_gives_every_model_its_own_floor_on_its_own_histories(tmp_path):
    from evaluation import diagnose_gp as dg

    def ref(floor):
        r = {"student": {"hit10": 0.5}, "GP": {"hit10": floor}, "step_student": 0.1, "step_target": 0.1,
             "dist": {"tv10": 0.6, "floor10": floor, "tv50": 0.3, "floor50": floor / 2, "ce": 3.0}}
        return {"fid": "gp-1", "family": "gp", "group": "m32", "n_init": 5, "ls": 0.1,
                "score": {"gp": -2.0, "student:plain": -1.9, **{f"student>gp:{h}": -2.0 for h in (0, *dg.HANDOVER)},
                          **{f"gp>student:{h}": -2.0 for h in dg.HANDOVER}},
                "curve": {"gp": [0.0] * 41, "plain": [0.0] * 41},
                "next": {"own|2": r, "gp|2": r}}
    for n, f in (("a", 0.11), ("b", 0.77)):
        (tmp_path / f"{n}.jsonl").write_text(json.dumps(ref(f)) + "\n")
    out = tmp_path / "r.txt"
    dg.main(["report", "--run", f"a={tmp_path / 'a.jsonl'}", "--run", f"b={tmp_path / 'b.jsonl'}", "--output", str(out)])
    own = out.read_text().split("distribution of the next point on its own histories")[1]
    assert "0.110" in own and "0.770" in own and "GP itself (b)" in out.read_text()
