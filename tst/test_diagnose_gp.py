"""The diagnosis must give a perfect score to a student that is the real GP, and find errors that are put in on purpose."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from datagen.functions import Function
from datagen.optimizers import Q, gp_ucb, initial_design
from evaluation import diagnose_gp as dg
from evaluation.match import grid


class GPStudent:
    """Same interface as evaluation.rollout.Student; its next point is the target of the real GP, shifted and blurred."""
    numbers, comma = list(range(1000)), 1000

    def __init__(self, shift=0, blur=0.0):
        self.shift, self.blur, self.H, self.T = shift, blur, [], {}

    def prompt(self, tag, k, y, n_init, notes=None):
        self.H.append((np.array(k) / (Q - 1), np.array(y)))
        return [len(self.H) - 1]

    def target(self, h):
        if h not in self.T:
            gp = dg.fit(*self.H[h])
            self.T[h] = np.clip(np.rint(dg.propose(gp, 4.0, dg.LONG, np.random.default_rng(1)) * (Q - 1)).astype(int) + self.shift, 0, Q - 1)
        return self.T[h]

    def number_probs(self, ids, batch):
        out = np.zeros((len(ids), Q))
        for j, s in enumerate(ids):
            t = self.target(s[0])[0 if len(s) == 1 else 1]
            p = np.exp(-0.5 * ((np.arange(Q) - t) / self.blur) ** 2) if self.blur else (np.arange(Q) == t).astype(float)
            out[j] = p / p.sum()
        return torch.tensor(out)


def run(monkeypatch, tmp_path, student, name):
    import evaluation.rollout as ro
    monkeypatch.setattr(ro, "Student", lambda *a, **k: student)
    f = tmp_path / f"{name}_0.jsonl"
    dg.main(["student", "--checkpoint_dir", "x", "--functions", "2", "--rosen", "0", "--ks", "1", "3", "12", "--handover", "15", "--output", str(f)])
    ref = tmp_path / f"{name}.ref.jsonl"
    D = [json.loads(l) for l in open(f)]
    R = [json.loads(dg.reference_function((d, 8, True))) for d in D]
    ref.write_text("\n".join(json.dumps(r) for r in R) + "\n")
    return D, R, ref


def mean(R, src, who, c):
    return np.mean([r[who][c] for d in R for key, r in d["next"].items() if key.startswith(src) and c in r.get(who, {})])


def test_perfect_shifted_and_blurred_student(monkeypatch, tmp_path):
    D, R, ref = run(monkeypatch, tmp_path, GPStudent(), "perfect")
    for d, r in zip(D, R):
        fn = Function(d["family"], d["i"])
        X0 = initial_design(d["i"], 0)
        assert d["gp"]["k"] == grid(gp_ucb(f"{fn.fid}|0|m32", fn, X0))                 # the run of the training corpus
        assert r["score"]["student>gp:0"] == r["score"]["gp"]                          # handover after 0 proposals
        assert d["gp_then_student"]["15"]["k"][:d["n_init"] + 15] == d["gp"]["k"][:d["n_init"] + 15]
        assert all(abs(x["mass"] - 1) < 1e-6 and len(x["draws"]) == dg.DRAWS for x in d["next"].values())
        assert "own|1" not in d["next"] and "shuffled|12" in d["next"]
    assert mean(R, "gp", "student", "hit10") > 0.8 and mean(R, "gp", "student", "better") < 0.01
    assert mean(R, "gp", "student", "hit10") >= mean(R, "gp", "GP", "hit10")           # the teacher's own search is shorter
    assert mean(R, "shuffled", "student", "tv") < 0.35                                 # a GP does not depend on the order

    _, B, _ = run(monkeypatch, tmp_path, GPStudent(blur=12.0), "blurred")
    assert mean(B, "gp", "student", "spread") > 10 > mean(B, "gp", "student", "offset")
    assert mean(B, "gp", "student", "moved10") > 0.8 > mean(B, "gp", "student", "unmoved10")   # the peak is right
    _, S, _ = run(monkeypatch, tmp_path, GPStudent(shift=25, blur=3.0), "shifted")
    assert mean(S, "gp", "student", "offset") > 20 > mean(S, "gp", "student", "spread")
    assert mean(S, "gp", "student", "moved10") < 0.4                                   # moving to the peak cannot help

    out = tmp_path / "report.txt"
    dg.main(["report", "--run", f"a={ref}", "--run", f"b={tmp_path / 'blurred.ref.jsonl'}", "--output", str(out)])
    assert "which GP?" in out.read_text() and "handover" in out.read_text()


def test_local_peak_and_smoothing():
    J = np.zeros((Q, Q))
    J[500:505, 300:305] = 1e-3
    J[900, 900] = 0.5
    rows = list(range(470, 531))
    assert dg.local_peak(J[rows], rows, [510, 310]) == [502, 302]
    assert dg.local_peak(J[rows], rows, [100, 100]) == [100, 100]              # zero-mass window stays put
    assert np.isclose(dg.smooth(J)[502, 302], 25e-3) and np.isclose(dg.smooth(J)[900, 900], 0.5)


def test_next_choices_keeps_dropped_row_mass_in_rest():
    class TailStudent:
        numbers, comma = list(range(1000)), 1000

        def prompt(self, tag, k, y, n_init, notes=None):
            return [0]

        def number_probs(self, ids, batch):
            out = np.zeros((len(ids), Q))
            for j, s in enumerate(ids):
                if len(s) == 1:                                                # P(k0=0) = 0.999, others 1e-6 (<= keep=1e-5)
                    out[j] = 1e-3 / (Q - 1)
                    out[j, 0] = 0.999
                else:
                    out[j, 0] = 1.0
            return torch.tensor(out)

    (r, _), = dg.next_choices(TailStudent(), [([[0, 0]], [0.0], 1, {})], ["gp-0|gp|1"], batch=16, keep=1e-5)
    assert np.isclose(r["mass"], 0.999) and np.isclose(r["tiles"]["p"][0], 0.999) and np.isclose(r["tiles"]["rest"], 0.001)


def test_shuffle_keeps_points_and_initial_design():
    k, y = [[i, i] for i in range(12)], list(range(12))
    a, b = dg.shuffled(k, y, 5, "x")
    assert sorted(b) == y and sorted(b[:5]) == y[:5] and a != k and [p[0] for p in a] == b


class ScratchGPStudent(GPStudent):
    """A scratchpad model: before every point it writes two numbers between open and close, which it ignores."""
    open, close, scratch = 1001, 1002, True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.prompts = []

    def prompt(self, tag, k, y, n_init, notes=None):
        self.prompts.append(dict(notes or {}))
        return super().prompt(tag, k, y, n_init)

    from evaluation.rollout import Student as _Student                  # before run() replaces it
    with_scratch = _Student.with_scratch

    def number_probs(self, ids, batch):
        out, real = torch.zeros((len(ids), Q)), []
        for j, s in enumerate(ids):
            if self.open in s and self.close not in s:              # inside the scratchpad: any number, mostly 500
                out[j] = 1e-3
                out[j, 500] = 1.0
                out[j] /= out[j].sum()
            else:
                real.append(j)
        if real:
            strip = [[s[0]] + (s[s.index(self.close) + 1:] if self.close in s else s[1:]) for s in (ids[j] for j in real)]
            out[real] = super().number_probs(strip, batch).float()
        return out


def test_scratchpad_student(monkeypatch, tmp_path):
    st = ScratchGPStudent()
    D, R, _ = run(monkeypatch, tmp_path, st, "scratch")
    for d in D:
        n0 = d["n_init"]
        assert len(d["gp"]["notes"]) == 50 - n0 and all(len(c) == 2 for c in d["gp"]["notes"])     # the teacher's
        assert all(c is not None for c in d["runs"]["plain"]["notes"])                                 # its own
        assert all(len(x["draws"]) == dg.DRAWS for x in d["next"].values())
        assert "tiles" in d["next"]["gp|3"] and "tiles" not in d["next"]["shuffled|3"]
    assert any(len(p) > 0 for p in st.prompts)                     # histories carried their scratchpads
    assert mean(R, "gp", "student", "hit10") > 0.8                  # the scratchpad does not get in the way of a perfect copy
    assert all("dist" in r for d in R for k, r in d["next"].items() if not k.startswith("shuffled"))
