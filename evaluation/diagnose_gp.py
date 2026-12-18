"""Why does the student miss the GP? Every choice of the student is compared with what the real GP would do on the same history.
    python -m evaluation.diagnose_gp student --checkpoint_dir ckpt/final --marker --output diag/run_0.jsonl --shard 0/4     (GPU)
    python -m evaluation.diagnose_gp reference --student 'diag/run_[0-9]*.jsonl' --output diag/run.ref.jsonl                (CPU)
    python -m evaluation.diagnose_gp report --run 80M=diag/run.ref.jsonl [--run 30M=...] --output diagnose.txt              (CPU)

k counts the proposals after the shared initial design. Distances are in grid steps (1 step = 0.001), the larger of both axes.
student    tag GP, per function (initial design of seed 0):
  runs      closed loop from the initial design with two decoders: "plain" draws each point from the model; "peak" draws a
            point and then moves to the most likely cell within PEAK_W steps (probabilities smoothed over 5 x 5 cells).
  handover  the first h proposals are the real GP's, the student (plain) does the rest
  next      the student's distribution of the next point after k - 1 proposals of  gp: a run of the real GP,  own: its own plain
            run,  shuffled: the GP run with the order of the initial points and of the proposals shuffled (a GP ignores order)
reference  refits the GP on the same histories. target = its best next point, found with the long search.
  GP row    draws of the real teacher (search as in the training data, --gp_search) go through the same measures as the student's:
            it shows what a perfect imitation scores.
  variants  targets of other GPs: does the student behave like one of them rather than like the teacher?
  handover  the student's first h proposals, then the real GP
report
  hit10/hit50   share of draws within 10 / 50 steps of the target
  miss, offset, spread   of the draws within 50 steps: median distance; distance of their mean from the target (a shifted peak)
                and their root mean square distance from that mean (an unsure model)
  better        median share of the square that the GP rates higher than the draw (0 = the target itself)
  peak10        is the most likely cell within 10 steps of the target
  unmoved10, moved10     hit10 of the same few draws, as drawn and after moving each to its nearest peak
  step/target step       distance of the draws to the best point so far, relative to that of the target (< 1: too local)
  distribution  does the student draw its next point from the same distribution as the teacher? On every history, 2 x N
                draws of the teacher (its own search, --dist_draws N) and N draws of the student, counted in tiles of 10 x 10
                and 50 x 50 steps. tv = total variation distance between the student's and the teacher's first N draws;
                floor = the same between the teacher's two sets, what a perfect imitation scores (per model: on own histories
                every model has its own). ce = mean -log of the student's probability of the tiles of all 2N teacher draws
                (lower is better; for a scratchpad model the map mixes SCRATCH_DRAWS scratchpads).
Scratchpad models (--scratch, variant log_marker_ls) write the GP's length scales before every point, also in the history:
GP and shuffled histories get the teacher's, own histories the student's own. Their draws are independent (scratchpad,
point) samples; their maps mix SCRATCH_DRAWS scratchpads drawn with the same random numbers on every history of a step.
Intervals: 95%, bootstrap over functions."""
import argparse
import glob
import json
import os
import time
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from datagen import gp_np
from datagen.functions import Function, seed_of
from datagen.generate import BASE, N_TEST
from datagen.optimizers import BETA, LS_BOUNDS, OS_BOUNDS, Q, SEARCH, TRIALS, gp_ucb, initial_design, snap
from evaluation.match import grid, lines, open_resumed

KS = (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40)
HANDOVER = (5, 10, 15, 20, 30)
LONG = SEARCH["long"]
DRAWS, MOVED, PEAK_W, NEAR = 128, 16, 30, 50
SCRATCH_DRAWS, TILE_KEEP, DIST = 4, 1e-5, 32   # scratchpads per map (mixture); tiles stored; teacher draws per set
VARIANTS = ("fixed_ls", "isotropic", "beta1", "beta0", "beta9")


# --------------------------------------------------------------------------------------------- real GP
def gp_run(fn, X0, label, search, seed=0):
    """The teacher continues X0. With the initial design and label None this is the run of the training corpus."""
    key = f"{fn.fid}|{seed}|m32" if label is None else f"diag|{label}|{fn.fid}|{seed}|m32"
    return gp_ucb(key, fn, np.asarray(X0, float), search=search)


def fit(X, y, variant=None):
    """GP on a history, as in datagen.optimizers.gp_ucb."""
    z = -np.asarray(y, float)
    z = (z - z.mean()) / max(z.std(ddof=1), 1e-9)
    if variant == "fixed_ls":                          # the middle of the range the functions are drawn from, whatever the data say
        return gp_np.GP(X, z, "m32", np.full(2, np.sqrt(0.05 * 0.5)), 1.0, 1e-6)
    ls, var, _ = gp_np.fit_mle(X, z, "m32", LS_BOUNDS, OS_BOUNDS, noise=1e-6)
    if variant == "isotropic":
        ls = np.full(2, np.exp(np.log(ls).mean()))
    return gp_np.GP(X, z, "m32", ls, var, 1e-6)


def propose(gp, beta, search, rng):
    return snap(gp_np.propose_ucb(gp, beta, *search, rng)[0])


# --------------------------------------------------------------------------------------------- student
def smooth(J, r=2):
    """Sum over (2r + 1)^2 cells."""
    C = np.pad(J, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    n = 2 * r + 1
    return C[n:, n:] - C[:-n, n:] - C[n:, :-n] + C[:-n, :-n]


def local_peak(J, rows, p, w=PEAK_W):
    """Most likely cell (smoothed) within w steps of p. J: probabilities of the k0 values `rows` (consecutive or not) x 1000."""
    lo0, hi0, lo1, hi1 = max(p[0] - w, 0), min(p[0] + w, Q - 1), max(p[1] - w, 0), min(p[1] + w, Q - 1)
    W = np.zeros((hi0 - lo0 + 1, hi1 - lo1 + 1))
    for j, a in enumerate(rows):
        if lo0 <= a <= hi0:
            W[a - lo0] = J[j, lo1:hi1 + 1]
    if W.max() == 0:
        return list(p)
    a, b = np.unravel_index(smooth(W).argmax(), W.shape)
    return [int(a + lo0), int(b + lo1)]


def second_probs(student, prompts, rows, batch):
    """P(k1 | k0) for every k0 in rows[j] of every prompt j -> list of (len(rows[j]) x 1000) arrays."""
    ids = [s + [int(student.numbers[a]), student.comma] for s, R in zip(prompts, rows) for a in R]
    P, out, at = student.number_probs(ids, batch).double().numpy(), [], 0
    for R in rows:
        out.append(P[at:at + len(R)])
        at += len(R)
    return out


def draw(rng, p):
    c = np.cumsum(p)
    return int(min(np.searchsorted(c, rng.random() * c[-1], side="right"), len(p) - 1))


def is_scratch(student):
    return getattr(student, "scratch", False)


def with_scratch(student, prompts, rngs, batch):
    """Scratchpads drawn with one generator per prompt -> prompts and codes."""
    return student.with_scratch(prompts, ["GP"] * len(prompts), lambda ids, rows: [
        draw(rngs[j], p) for j, p in zip(rows, student.number_probs([ids[j] for j in rows], batch).double().numpy())])


def continue_runs(student, fns, starts, n_init, decoder, label, batch, tag="GP", notes=None):
    """Closed loop until TRIALS points. starts: points on the grid, one list per function; notes: the scratchpads of the
    start (dicts t -> codes; scratchpad models). Returns points, values and scratchpads."""
    K = [[list(p) for p in s] for s in starts]
    Y = [f(np.array(k) / (Q - 1)).tolist() for f, k in zip(fns, K)]
    N = [dict(n) for n in notes] if notes is not None else [{} for _ in fns]
    rngs = [np.random.default_rng(seed_of("diag-student", label, decoder, f.fid)) for f in fns]
    while True:
        live = [j for j in range(len(fns)) if len(K[j]) < TRIALS]
        if not live:
            return K, Y, N
        prompts = [student.prompt(tag, K[j], Y[j], n_init[j], N[j]) for j in live]
        if is_scratch(student):
            prompts, codes = with_scratch(student, prompts, [rngs[j] for j in live], batch)
            for j, c in zip(live, codes):
                N[j][len(K[j])] = c
        P0 = student.number_probs(prompts, batch).double().numpy()
        k0 = [draw(rngs[j], p) for j, p in zip(live, P0)]
        near = [[a] if decoder == "plain" else list(range(max(a - PEAK_W - 2, 0), min(a + PEAK_W + 2, Q - 1) + 1)) for a in k0]
        P1 = second_probs(student, prompts, near, batch)
        for j, p0, a, R, p1 in zip(live, P0, k0, near, P1):
            p = [a, draw(rngs[j], p1[R.index(a)])]
            if decoder == "peak":
                p = local_peak(p0[R, None] * p1, R, p)
            K[j].append(p)
            Y[j].append(float(fns[j](np.array([p]) / (Q - 1))[0]))


def joint(student, prompts, batch, keep):
    """Probabilities of the next point: per prompt the rows k0 with P(k0) > keep and P(k0, k1) on them."""
    P0 = student.number_probs(prompts, batch).double().numpy()
    rows = [np.flatnonzero(p > keep).tolist() for p in P0]
    P1 = second_probs(student, prompts, rows, batch)
    return [(p0[R, None] * p1, R) for p0, R, p1 in zip(P0, rows, P1)]


def step_of(lab):
    """fid|src|k -> fid|k: the scratchpads of a map use the same random numbers on the GP, own and shuffled history of a step."""
    fid, _, k = lab.split("|")
    return f"{fid}|{k}"


def scratch_joint(student, prompts, labels, batch, keep):
    """A scratchpad model: the map of the next point mixes over SCRATCH_DRAWS sampled scratchpads per history."""
    big, owner = [], []
    for m in range(SCRATCH_DRAWS):
        rngs = [np.random.default_rng(seed_of("diag-scratch", step_of(lab), m)) for lab in labels]
        big += with_scratch(student, prompts, rngs, batch)[0]
        owner += list(range(len(prompts)))
    F = [np.zeros((Q, Q)) for _ in prompts]
    for o, (J, R) in zip(owner, joint(student, big, batch, keep)):
        F[o][R] += J / SCRATCH_DRAWS
    out = []
    for f in F:
        R = np.flatnonzero(f.sum(1) > 0).tolist()
        out.append((f[R], R))
    return out


def sample_points(student, prompts, labels, n, batch):
    """n independent draws per prompt of a scratchpad model: a scratchpad, then the point given it."""
    big = [p for p in prompts for _ in range(n)]
    rngs = [np.random.default_rng(seed_of("diag-next", lab, i)) for lab in labels for i in range(n)]
    big, _ = with_scratch(student, big, rngs, batch)
    k0 = [draw(r, p) for r, p in zip(rngs, student.number_probs(big, batch).double().numpy())]
    big = [s + [int(student.numbers[a]), student.comma] for s, a in zip(big, k0)]
    k1 = [draw(r, p) for r, p in zip(rngs, student.number_probs(big, batch).double().numpy())]
    pts = [[a, b] for a, b in zip(k0, k1)]
    return [pts[j * n:(j + 1) * n] for j in range(len(prompts))]


def next_choices(student, hist, labels, batch, keep=1e-5):
    """hist: (k, y, n_init[, notes]) per history. Draws, peak and moved draws of the next point, and the map in 10 x 10-step
    tiles (stored sparsely, except for shuffled histories, where only their distance to the true order is needed)."""
    prompts = [student.prompt("GP", *h) for h in hist]
    scratch = is_scratch(student)
    JR = scratch_joint(student, prompts, labels, batch, keep) if scratch else joint(student, prompts, batch, keep)
    S = sample_points(student, prompts, labels, DRAWS, batch) if scratch else None
    out = []
    for j, ((J, R), lab) in enumerate(zip(JR, labels)):
        mass = J.sum()
        if scratch:
            D = S[j]
        else:
            rng = np.random.default_rng(seed_of("diag-next", lab))
            c = rng.choice(J.size, DRAWS, p=J.ravel() / mass)
            D = [[int(R[a]), int(b)] for a, b in zip(*np.unravel_index(c, J.shape))]
        F = np.zeros((Q, Q))
        F[R] = J
        raw_tiles = F.reshape(100, 10, 100, 10).sum((1, 3))
        tiles = raw_tiles / mass
        pk = np.unravel_index(smooth(F).argmax(), F.shape)
        r = {"draws": D, "peak": [int(pk[0]), int(pk[1])], "moved": [local_peak(J, R, d) for d in D[:MOVED]],
             "mass": float(mass), "entropy": float(-(J[J > 0] / mass * np.log(J[J > 0] / mass)).sum())}
        if lab.split("|")[1] != "shuffled":
            big = np.flatnonzero(raw_tiles.ravel() >= TILE_KEEP)
            kept = np.round(raw_tiles.ravel()[big], 7)
            r["tiles"] = {"i": big.tolist(), "p": kept.tolist(), "rest": float(max(1 - kept.sum(), 0.0))}
        out.append((r, tiles))
    return out


def shuffled(k, y, n0, lab):
    r = np.random.default_rng(seed_of("diag-shuffle", lab))
    o = np.concatenate([r.permutation(n0), n0 + r.permutation(len(k) - n0)])
    return [k[i] for i in o], [y[i] for i in o]


def teacher_notes(k, y, n0):
    """The teacher's length-scale codes before each proposal of a history (k on the grid): {t: codes}."""
    from datagen.augment_gp import ls_codes
    return {n0 + i: c for i, c in enumerate(ls_codes(k, y, n0))}


def cmd_student(a):
    from evaluation.rollout import Student
    s, n = map(int, a.shard.split("/"))
    todo = [(fam, BASE + j) for fam, m in (("gp", a.functions), ("rosen", a.rosen)) for j in range(m)][s::n]
    out = Path(a.output)
    done = {d["fid"] for d in lines(out)} if out.exists() else set()
    todo = [t for t in todo if f"{t[0]}-{t[1]}" not in done]
    student = Student(a.checkpoint_dir, a.marker, scratch=a.scratch)
    print(f"{len(todo)} functions to do, {len(done)} done", flush=True)
    t0 = time.time()
    with open_resumed(out) as fh:
        for b in range(0, len(todo), a.chunk):
            fns = [Function(*t) for t in todo[b:b + a.chunk]]
            X0 = [initial_design(f.i, 0) for f in fns]
            n0 = [len(x) for x in X0]
            G = [grid(gp_run(f, x, None, a.gp_search)) for f, x in zip(fns, X0)]
            Gy = [f(np.array(k) / (Q - 1)).tolist() for f, k in zip(fns, G)]
            sc = is_scratch(student)
            GN = [teacher_notes(g, gy, m) if sc else {} for g, gy, m in zip(G, Gy, n0)]   # the teacher's length scales
            runs, hand = {}, {}
            for dec in a.decoders:
                runs[dec] = continue_runs(student, fns, [g[:m] for g, m in zip(G, n0)], n0, dec, "run", a.batch)
            for h in a.handover:
                hand[h] = continue_runs(student, fns, [g[:m + h] for g, m in zip(G, n0)], n0, "plain", f"after{h}", a.batch,
                                        notes=[{t: c for t, c in gn.items() if t < m + h} for gn, m in zip(GN, n0)])
            listed = lambda N, m: [N.get(t) for t in range(m, TRIALS)] if sc else None
            for j, f in enumerate(fns):
                d = {"fid": f.fid, "family": f.family, "i": f.i, "group": f.group, "n_init": n0[j], "gp_search": a.gp_search,
                     "gp": {"k": G[j], "y": Gy[j], "notes": listed(GN[j], n0[j])},
                     "runs": {dec: {"k": R[0][j], "y": R[1][j], "notes": listed(R[2][j], n0[j])} for dec, R in runs.items()},
                     "gp_then_student": {str(h): {"k": R[0][j], "y": R[1][j]} for h, R in hand.items()}, "next": {}}
                H, lab = [], []
                own_notes = runs["plain"][2][j]
                for k in a.ks:
                    L = n0[j] + k - 1
                    sk, sy = shuffled(G[j][:L], Gy[j][:L], n0[j], f"{f.fid}|{k}")
                    for src, kk, yy, nn in (("gp", G[j], Gy[j], GN[j]), ("own", d["runs"]["plain"]["k"], d["runs"]["plain"]["y"], own_notes),
                                            ("shuffled", sk, sy, None)):
                        if (src == "shuffled" and not a.shuffle) or (src == "own" and k == 1):
                            continue                   # at k = 1 own and gp are the same history
                        if sc and src == "shuffled":   # the teacher's length scales on the shuffled order
                            nn = teacher_notes(sk, sy, n0[j])
                        H.append((kk[:L], yy[:L], n0[j], {t: c for t, c in (nn or {}).items() if t < L}))
                        lab.append(f"{f.fid}|{src}|{k}")
                N = next_choices(student, H, lab, a.batch)
                tiles = {q: t for q, (_, t) in zip(lab, N)}
                for q, (r, t) in zip(lab, N):
                    _, src, k = q.split("|")
                    if src == "shuffled":              # total variation distance to the same history in the true order
                        r["tv"] = float(np.abs(t - tiles[f"{f.fid}|gp|{k}"]).sum() / 2)
                    d["next"][f"{src}|{k}"] = r
                fh.write(json.dumps(d) + "\n")
                fh.flush()
            print(f"  {min(b + a.chunk, len(todo))}/{len(todo)}, {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------------- reference
def measures(P, target, gp, A):
    """Draws P (m x 2, grid) against the target; A: sorted acquisition values of a regular grid."""
    P, t = np.asarray(P, float), np.asarray(target, float)
    dist = np.abs(P - t).max(1)
    u = gp_np.ucb(gp, P / (Q - 1), BETA)
    r = {"hit10": float((dist <= 10).mean()), "hit50": float((dist <= NEAR).mean()),
         "better": float(np.median(1 - np.searchsorted(A, u, side="right") / len(A)))}
    N = P[dist <= NEAR]
    if len(N) >= 4:
        m = N.mean(0)
        r.update(miss=float(np.median(dist[dist <= NEAR])), offset=float(np.linalg.norm(m - t)),
                 spread=float(np.sqrt(((N - m) ** 2).sum(1).mean())))
    return r


def tile_counts(idx, res):
    """Flat indices of 10-step tiles -> counts in tiles of res (10 or 50) steps."""
    idx = np.asarray(idx)
    if res == 50:
        idx = (idx // 100 // 5) * 20 + (idx % 100) // 5
    u, c = np.unique(idx, return_counts=True)
    return dict(zip(u.tolist(), c.tolist()))


def tv(a, b, res):
    A, B = tile_counts(a, res), tile_counts(b, res)
    return 0.5 * sum(abs(A.get(t, 0) / len(a) - B.get(t, 0) / len(b)) for t in set(A) | set(B))


def tile_of(P):
    P = np.asarray(P)
    return (P[:, 0] // 10) * 100 + P[:, 1] // 10


def distribution(r, T):
    """The student's next point (its exact draws and its map) against 2N draws T of the teacher (grid points)."""
    n = len(T) // 2
    S, t = tile_of(r["draws"][:n]), tile_of(T)
    tiles = r["tiles"]
    pmap = dict(zip(tiles["i"], tiles["p"]))
    miss = tiles.get("rest", 0.0) / max(Q * Q // 100 - len(tiles["i"]), 1)   # a tile not stored: its share of the rest
    return {"tv10": tv(S, t[:n], 10), "tv50": tv(S, t[:n], 50), "floor10": tv(t[n:], t[:n], 10), "floor50": tv(t[n:], t[:n], 50),
            "ce": float(np.mean([-np.log(max(pmap.get(int(x), miss), 1e-12)) for x in t]))}


def reference_function(job):
    d, short, with_variants, *rest = job
    dist = rest[0] if rest else DIST
    fn, n0 = Function(d["family"], d["i"]), d["n_init"]
    g = np.linspace(0, 1, 101)
    C = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    score = lambda X: float(np.mean(fn.log_regret(fn(np.asarray(X, float)))))
    pts = lambda k: np.array(k) / (Q - 1)
    out = {"fid": d["fid"], "family": d["family"], "group": d["group"], "n_init": n0, "next": {},
           "ls": float(np.exp(np.mean(np.log(fn.spec["ls"])))) if "ls" in fn.spec else None,
           "score": {"gp": score(pts(d["gp"]["k"])), **{f"student:{q}": score(pts(r["k"])) for q, r in d["runs"].items()}}}
    out["curve"] = {q: np.round(fn.log_regret(np.array(r["y"]))[n0 - 1:n0 + 40], 4).tolist()
                    for q, r in [("gp", d["gp"])] + list(d["runs"].items())}
    for h, r in d["gp_then_student"].items():
        out["score"][f"gp>student:{h}"] = score(pts(r["k"]))
    for h in (0, *HANDOVER):
        out["score"][f"student>gp:{h}"] = score(gp_run(fn, pts(d["runs"]["plain"]["k"][:n0 + h]), None if h == 0 else f"hand{h}", d["gp_search"]))
    for key, r in d["next"].items():
        src, k = key.split("|")
        L = n0 + int(k) - 1
        k_, y_ = (d["gp"]["k"], d["gp"]["y"]) if src != "own" else (d["runs"]["plain"]["k"], d["runs"]["plain"]["y"])
        X, y = pts(k_[:L]), np.array(y_[:L])
        try:
            gp = fit(X, y)
            rng = np.random.default_rng(seed_of("diag-ref", d["fid"], key))
            target = np.rint(propose(gp, BETA, LONG, rng) * (Q - 1)).astype(int)
            A = np.sort(gp_np.ucb(gp, C, BETA))
            row = {"student": measures(r["draws"], target, gp, A)}
            row["student"].update(
                peak10=float(np.abs(np.array(r["peak"]) - target).max() <= 10), entropy=r["entropy"],
                moved10=float((np.abs(np.array(r["moved"]) - target).max(1) <= 10).mean()),
                unmoved10=float((np.abs(np.array(r["draws"][:len(r["moved"])]) - target).max(1) <= 10).mean()))
            if "tv" in r:
                row["student"]["tv"] = r["tv"]
            inc = X[int(np.argmin(y))]
            row["step_target"] = float(np.linalg.norm(target / (Q - 1) - inc))
            row["step_student"] = float(np.median(np.linalg.norm(pts(r["draws"]) - inc, axis=1)))
            if src != "shuffled" and dist > 0 and "tiles" in r:
                r2 = np.random.default_rng(seed_of("diag-dist-teacher", d["fid"], key))   # own stream: the other measures stay as they were
                T2 = [np.rint(propose(gp, BETA, SEARCH[d["gp_search"]], r2) * (Q - 1)).astype(int) for _ in range(2 * dist)]
                row["dist"] = distribution(r, T2)
            if src != "shuffled":
                T = [np.rint(propose(gp, BETA, SEARCH[d["gp_search"]], rng) * (Q - 1)).astype(int) for _ in range(short)]
                row["GP"] = measures(T, target, gp, A)
                if with_variants:
                    P = np.array(r["draws"])
                    V = {"fixed_ls": (fit(X, y, "fixed_ls"), BETA), "isotropic": (fit(X, y, "isotropic"), BETA),
                         "beta1": (gp, 1.0), "beta0": (gp, 0.0), "beta9": (gp, 9.0)}
                    for q, (gq, beta) in V.items():
                        t = np.rint(propose(gq, beta, LONG, rng) * (Q - 1)).astype(int)
                        row[f"variant:{q}"] = {"student": float((np.abs(P - t).max(1) <= NEAR).mean()),
                                               "GP": float((np.abs(np.array(T) - t).max(1) <= NEAR).mean())}
            out["next"][key] = row
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue                                   # the GP cannot be fitted on this history (the teacher then plays randomly)
    return json.dumps(out)


def cmd_reference(a):
    D = {}
    for p in sorted(x for g in a.student for x in glob.glob(g)):
        for d in lines(p):
            D[d["fid"]] = d
    assert D, f"no results at {a.student}"
    out = Path(a.output)
    done = {d["fid"] for d in lines(out)} if out.exists() else set()
    jobs = [(d, a.short, not a.no_variants, a.dist_draws) for f, d in D.items() if f not in done]
    print(f"{len(jobs)} functions, {len(done)} done", flush=True)
    t0 = time.time()
    with open_resumed(out) as fh, get_context("spawn").Pool(a.workers) as pool:
        for m, line in enumerate(pool.imap_unordered(reference_function, jobs), 1):
            fh.write(line + "\n")
            fh.flush()
            if m % 50 == 0:
                print(f"  {m}/{len(jobs)}, {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------------- report
PHASES = {"1-3": (1, 3), "5-12": (5, 12), "16-25": (16, 25), "30-40": (30, 40)}


def ci(x):
    from datagen.check_corpus import boot_ci
    x = np.asarray(x, float)
    return "{:+.3f} [{:+.3f}, {:+.3f}]".format(x.mean(), *boot_ci(x))


def pick(R, src, lo, hi, get):
    """Mean over functions of the mean over the k of a phase."""
    per = []
    for d in R:
        v = [get(r) for key, r in d["next"].items() if key.split("|")[0] == src and lo <= int(key.split("|")[1]) <= hi]
        v = [x for x in v if x is not None]
        if v:
            per.append(np.mean(v))
    return float(np.mean(per)) if per else np.nan


def cmd_report(a):
    import pandas as pd
    pd.set_option("display.width", 220)
    runs = {}
    for r in a.run:
        name, path = r.split("=", 1)
        runs[name] = list(lines(path))
    out = [__doc__[__doc__.index("k counts"):]]

    def table(title, rows):
        if rows:
            out.append(f"\n== {title}\n" + pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}", na_rep="-"))

    for fam in ("gp", "rosen"):
        S = {n: [d for d in R if d["family"] == fam] for n, R in runs.items()}
        S = {n: R for n, R in S.items() if R}
        if not S:
            continue
        out.append(f"\n######## {fam} functions: " + ", ".join(f"{n} {len(R)}" for n, R in S.items()))
        rows = []
        for n, R in S.items():
            rows.append({"model": n, "functions": len(R), "GP": np.mean([d["score"]["gp"] for d in R]),
                         **{f"{q} - GP": ci([d["score"][f"student:{q}"] - d["score"]["gp"] for d in R])
                            for q in ("plain", "peak") if f"student:{q}" in R[0]["score"]}})
            if "student:peak" in R[0]["score"]:
                rows[-1]["peak - plain"] = ci([d["score"]["student:peak"] - d["score"]["student:plain"] for d in R])
        table("score (mean log regret): student minus GP; does moving to the nearest peak help?", rows)
        table("where the gap opens: log regret at proposal k, student (plain) minus GP",
              [{"model": n, **{f"k={k}": np.mean([d["curve"]["plain"][k] - d["curve"]["gp"][k] for d in R]) for k in (1, 5, 10, 15, 20, 25, 30, 35, 40)}}
               for n, R in S.items()])
        table("handover, score minus GP: the first h proposals by the student, then the real GP",
              [{"model": n, **{f"h={h}": ci([d["score"][f"student>gp:{h}"] - d["score"]["gp"] for d in R]) for h in (0, *HANDOVER)}} for n, R in S.items()])
        table("handover, score minus GP: the first h proposals by the real GP, then the student",
              [{"model": n, **{f"h={h}": ci([d["score"][f"gp>student:{h}"] - d["score"]["gp"] for d in R])
                               for h in HANDOVER if f"gp>student:{h}" in R[0]["score"]}} for n, R in S.items()])
        for src in ("gp", "own"):
            # on GP histories every model sees the same histories and one teacher row serves all; on its own histories every
            # model has its own, so each gets its own teacher row
            refs = [("GP itself", next(iter(S.values())))] if src == "gp" else [(f"GP itself ({n})", R) for n, R in S.items()]
            rows = []
            for ph, (lo, hi) in PHASES.items():
                for who, R in refs + list(S.items()):
                    w = "GP" if who.startswith("GP itself") else "student"
                    row = {"k": ph, "who": who}
                    for c in ("hit10", "hit50", "miss", "offset", "spread", "better"):
                        row[c] = pick(R, src, lo, hi, lambda r: r.get(w, {}).get(c))
                    if w == "student":
                        for c in ("peak10", "unmoved10", "moved10", "entropy"):
                            row[c] = pick(R, src, lo, hi, lambda r: r["student"].get(c))
                        row["step/target step"] = np.exp(pick(R, src, lo, hi, lambda r: np.log(max(r["step_student"], 1e-3) / max(r["step_target"], 1e-3))))
                    rows.append(row)
            table(f"next point on the histories of {'the real GP' if src == 'gp' else 'the student itself'}", rows)
            rows = []
            for ph, (lo, hi) in PHASES.items():
                for n, R in S.items():
                    if not any("dist" in r for d in R for r in d["next"].values()):
                        continue                       # a reference made before the distribution test
                    rows.append({"k": ph, "who": n, **{c: pick(R, src, lo, hi, lambda r: r.get("dist", {}).get(c))
                                                       for c in ("tv10", "floor10", "tv50", "floor50", "ce")}})
            table(f"distribution of the next point on {'GP' if src == 'gp' else 'its own'} histories: tv = student vs teacher, floor = "
                  f"teacher vs teacher on the same histories (a perfect copy scores the floor), ce = -log P(teacher's draws)", rows)
        rows = []
        for ph, (lo, hi) in PHASES.items():
            for who, R in [("GP itself", next(iter(S.values())))] + list(S.items()):
                w = "GP" if who == "GP itself" else "student"
                if "variant:beta0" not in next(iter(R[0]["next"].values())):
                    continue
                rows.append({"k": ph, "who": who, "teacher": pick(R, "gp", lo, hi, lambda r: r.get(w, {}).get("hit50")),
                             **{v: pick(R, "gp", lo, hi, lambda r: r.get(f"variant:{v}", {}).get(w)) for v in VARIANTS}})
        table("which GP? share of draws within 50 steps of the target of each GP (GP histories)", rows)
        table("shuffled history: total variation distance of the student's map to the unshuffled one (0 = order does not matter), and hit10",
              [{"model": n, **{f"{c} k={ph}": pick(R, "shuffled", lo, hi, lambda r: r["student"].get(c)) for c in ("tv", "hit10") for ph, (lo, hi) in PHASES.items()}}
               for n, R in S.items() if any(q.startswith("shuffled") for q in R[0]["next"])])
        rows = []
        for n, R in S.items():
            groups = [(g, [d for d in R if d["group"] == g]) for g in sorted({d["group"] for d in R})]
            if R[0]["ls"] is not None and len(R) >= 3:
                cut = np.quantile([d["ls"] for d in R], [1 / 3, 2 / 3])
                groups += [(f"length scale {q}", [d for d in R if np.searchsorted(cut, d["ls"]) == j]) for j, q in enumerate(("short", "medium", "long"))]
            for g, Z in groups:
                rows.append({"model": n, "group": g, "functions": len(Z), "plain - GP": ci([d["score"]["student:plain"] - d["score"]["gp"] for d in Z]),
                             **{f"hit10 k={ph}": pick(Z, "gp", lo, hi, lambda r: r["student"]["hit10"]) for ph, (lo, hi) in PHASES.items()}})
        table("by type of function", rows)
    text = "\n".join(out)
    print(text)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(text + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("student")
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--marker", action="store_true")
    p.add_argument("--scratch", action="store_true", help="the model writes the GP's length scales before a point")
    p.add_argument("--functions", type=int, default=400, help="gp test functions")
    p.add_argument("--rosen", type=int, default=100, help="rosen test functions, as a contrast")
    p.add_argument("--ks", type=int, nargs="+", default=list(KS))
    p.add_argument("--handover", type=int, nargs="*", default=list(HANDOVER))
    p.add_argument("--decoders", nargs="+", default=["plain", "peak"], choices=["plain", "peak"])
    p.add_argument("--gp_search", choices=list(SEARCH), default="short", help="of the teacher the student was trained on")
    p.add_argument("--no_shuffle", dest="shuffle", action="store_false")
    p.add_argument("--batch", type=int, default=512, help="sequences per forward pass")
    p.add_argument("--chunk", type=int, default=25, help="functions that are rolled out together")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--output", required=True)
    p = sub.add_parser("reference")
    p.add_argument("--student", nargs="+", required=True, help="output files of `student` (globs)")
    p.add_argument("--short", type=int, default=16, help="draws of the real teacher per history")
    p.add_argument("--dist_draws", type=int, default=DIST, help="N: the distribution test uses 2N teacher draws per history (0: off)")
    p.add_argument("--no_variants", action="store_true")
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--output", required=True)
    p = sub.add_parser("report")
    p.add_argument("--run", action="append", required=True, help="name=reference file")
    p.add_argument("--output", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "student":
        assert max(a.functions, a.rosen) <= N_TEST and "plain" in a.decoders, "needs test functions and the plain decoder"
    {"student": cmd_student, "reference": cmd_reference, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    main()
