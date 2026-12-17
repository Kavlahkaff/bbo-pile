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

    def prompt(self, tag, k, y, n_init):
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
    assert np.isclose(dg.smooth(J)[502, 302], 25e-3) and np.isclose(dg.smooth(J)[900, 900], 0.5)


def test_shuffle_keeps_points_and_initial_design():
    k, y = [[i, i] for i in range(12)], list(range(12))
    a, b = dg.shuffled(k, y, 5, "x")
    assert sorted(b) == y and sorted(b[:5]) == y[:5] and a != k and [p[0] for p in a] == b
