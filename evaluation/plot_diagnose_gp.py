"""Figures for the GP diagnosis (evaluation/diagnose_gp.py), from its raw files and the training logs.

    python evaluation/plot_diagnose_gp.py --diagnose fetched/capella_2026-12-18/v3/diagnose \
        --logs fetched/capella_2026-12-18/logs/bbo-pile-probe --out figures/gp_diagnosis

Reads <prefix>.ref.jsonl (reference) and <prefix>_<shard>.jsonl (student) for each model. Only `gp` functions are used.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

P = "ALL_BEST_log_noUNK_marker_qwen3_"
MODELS = {"5M": P + "5M_2.4B", "30M": P + "30M_2.4B_lr1e-3", "80M": P + "80M_2.4B_lr5e-4"}
CHECKPOINTS = {0.3: P + "80M_2.4B_lr5e-4@step-00043947", 0.6: P + "80M_2.4B_lr5e-4@step-00087894",
               0.9: P + "80M_2.4B_lr5e-4@step-00131841", 1.0: P + "80M_2.4B_lr5e-4"}
LONG = {"30M": "sel-train-ALL_BEST_log_noUNK_marker_qwen3_30M_9.6B_lr1e-3-*.out",
        "80M": "sel-train-ALL_BEST_log_noUNK_marker_qwen3_80M_9.6B_lr5e-4-*.out"}
TOKENS_PER_STEP = 16 * 1024
KS = (1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40)
HANDOVER = (5, 10, 15, 20, 30)

# reference palette (dataviz skill): categorical slots 1-3, an ordinal blue ramp for model size, chrome inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SIZE = {"5M": "#84b9f3", "30M": "#2370cd", "80M": "#0e3d7e"}
TEACHER = "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 4.5, "figure.dpi": 200, "savefig.dpi": 200,
        "savefig.bbox": "tight", "figure.facecolor": "white"})


def lines(path):
    with open(path) as fh:
        return [json.loads(x) for x in fh if x.strip()]


def load(d, prefix):
    ref = [r for r in lines(d / f"{prefix}.ref.jsonl") if r["family"] == "gp"]
    stu = {}
    for p in sorted(glob.glob(str(d / f"{glob.escape(prefix)}_[0-9]*.jsonl"))):
        for r in lines(p):
            if r["family"] == "gp":
                stu[r["fid"]] = r
    return ref, stu


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def per_k(ref, src, who, key, k):
    v = [r["next"][f"{src}|{k}"].get(who, {}).get(key) for r in ref if f"{src}|{k}" in r["next"]]
    return float(np.mean([x for x in v if x is not None]))


def finish(fig, ax, out, name, note=None):
    if note:
        fig.text(0.01, -0.02, note, color=INK2, fontsize=7, ha="left", va="top", wrap=True)
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", out / name)


def label_end(ax, x, y, text, color=INK, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords="offset points", color=color, fontsize=8, va="center")


# --------------------------------------------------------------------------------------------- figures
def fig_gap_over_run(R, out):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ks = np.arange(1, 41)
    for name, (ref, _) in R.items():
        D = np.array([np.array(r["curve"]["plain"]) - np.array(r["curve"]["gp"]) for r in ref])[:, 1:41]
        lo, hi = np.percentile(_boot_rows(D), [2.5, 97.5], axis=0)
        ax.fill_between(ks, lo, hi, color=SIZE[name], alpha=0.12, lw=0)
        ax.plot(ks, D.mean(0), color=SIZE[name], label=name)
        label_end(ax, 40, D.mean(0)[-1], name)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set(xlabel="proposal k after the initial design", ylabel="log regret, student − GP", xlim=(1, 44))
    ax.set_title("The gap to the GP opens after about ten proposals")
    ax.legend(loc="upper left")
    finish(fig, ax, out, "1_gap_over_run.png", "Tag GP, plain sampling, 400 gp functions, one initial design each. Bands: 95% bootstrap over functions.")


def _boot_rows(D, n=2000):
    idx = np.random.default_rng(0).integers(0, len(D), (n, len(D)))
    return D[idx].mean(1)


def fig_concentration(R, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1, 1.1]})
    for name in ("30M", "80M"):
        ref = R[name][0]
        g = np.sort([r["score"]["student:plain"] - r["score"]["gp"] for r in ref])[::-1]
        x = np.arange(1, len(g) + 1) / len(g)
        a.plot(x * 100, np.cumsum(g) / g.sum() * 100, color=SIZE[name], label=name)
    a.axvline(10, color=AXIS, lw=0.8, ls="--")
    a.axhline(100, color=AXIS, lw=0.8)
    a.set(xlabel="share of functions, worst first (%)", ylabel="cumulative share of the total gap (%)", xlim=(0, 100))
    a.set_title("10% of the functions carry most of the gap")
    a.legend(loc="lower right")
    ref = R["80M"][0]
    groups = ["m12", "m32", "m52", "rbf"]
    rng = np.random.default_rng(1)
    for i, grp in enumerate(groups):
        g = np.array([r["score"]["student:plain"] - r["score"]["gp"] for r in ref if r["group"] == grp])
        b.scatter(i + rng.uniform(-0.28, 0.28, len(g)), g, s=9, color=BLUE, alpha=0.45, lw=0)
        b.plot([i - 0.32, i + 0.32], [np.median(g)] * 2, color=INK, lw=1.6)
        b.plot([i - 0.32, i + 0.32], [g.mean()] * 2, color=INK, lw=1.0, ls=":")
    b.axhline(0, color=AXIS, lw=0.8)
    b.set_xticks(range(4), ["m12\n(roughest)", "m32", "m52", "rbf\n(smoothest)"])
    b.set(ylabel="score, student − GP (per function)")
    b.set_title("The large losses sit on smooth functions (80M)")
    b.plot([], [], color=INK, lw=1.6, label="median")
    b.plot([], [], color=INK, lw=1.0, ls=":", label="mean")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    finish(fig, a, out, "2_gap_concentration.png", "Score = mean log regret over the run. Left: above 100% because the student beats the GP on some functions, which offsets part of the total. Right: each dot is one gp function (100 per kernel type).")


def fig_own_vs_gp(R, out):
    ref = R["80M"][0]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ks = np.array(KS)
    ceil = [np.mean([per_k(ref, "gp", "GP", "hit10", k)] + ([per_k(ref, "own", "GP", "hit10", k)] if k > 1 else [])) for k in KS]
    ax.plot(ks, ceil, color=TEACHER, ls="--", label="GP itself (ceiling)")
    label_end(ax, 40, ceil[-1], "GP itself (ceiling)", INK2)
    for src, col, lab in (("gp", BLUE, "on GP histories"), ("shuffled", AQUA, "on shuffled GP histories"), ("own", ORANGE, "on its own histories")):
        kk = [k for k in KS if not (src == "own" and k == 1)]
        y = [per_k(ref, src, "student", "hit10", k) for k in kk]
        ax.plot(kk, y, color=col, marker="o", label=lab)
        label_end(ax, 40, y[-1], lab)
    ax.set(xlabel="proposal k", ylabel="share of draws within 10 steps of the GP's target", ylim=(0, 0.9), xlim=(0, 58), xticks=[0, 10, 20, 30, 40])
    ax.set_title("On its own histories, the student stops getting closer to the GP (80M)")
    finish(fig, ax, out, "3_own_vs_gp_histories.png",
           "Target: the GP refitted on the same history, best next point by long search. Ceiling: draws of the real teacher (short search, as in training).")


def fig_step(R, out):
    ref = R["80M"][0]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3), sharey=True)
    for ax, src, title in zip(axes, ("gp", "own"), ("On GP histories: the student follows", "On its own histories: the GP would explore")):
        kk = [k for k in KS if not (src == "own" and k == 1)]
        T = [np.median([r["next"][f"{src}|{k}"]["step_target"] for r in ref if f"{src}|{k}" in r["next"]]) for k in kk]
        S = [np.median([r["next"][f"{src}|{k}"]["step_student"] for r in ref if f"{src}|{k}" in r["next"]]) for k in kk]
        ax.plot(kk, T, color=TEACHER, ls="--", marker="o", label="GP's target")
        ax.plot(kk, S, color=BLUE, marker="o", label="student's draws")
        ax.set_yscale("log")
        ax.set(xlabel="proposal k", xlim=(0, 42))
        ax.set_title(title)
        ax.grid(True, which="major", axis="y")
    axes[0].set_ylabel("distance to the best point so far\n(median, share of the axis)")
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=2)
    finish(fig, axes[0], out, "4_step_size.png", "80M. Late in its own runs the student refines locally where the GP, given the same points, would still search 4-9% of the axis away.")


def fig_handover(R, out):
    ref = R["80M"][0]
    full = boot([r["score"]["student:plain"] - r["score"]["gp"] for r in ref])
    hs = (0, *HANDOVER)
    a = [boot([r["score"][f"student>gp:{h}"] - r["score"]["gp"] for r in ref]) for h in hs]
    b = [full] + [boot([r["score"][f"gp>student:{h}"] - r["score"]["gp"] for r in ref]) for h in HANDOVER]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for vals, col, lab in ((a, ORANGE, "student first h, then the real GP"), (b, BLUE, "real GP first h, then the student")):
        m, lo, hi = map(np.array, zip(*vals))
        ax.fill_between(hs, lo, hi, color=col, alpha=0.12, lw=0)
        ax.plot(hs, m, color=col, marker="o", label=lab)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set(xlabel="handover after h proposals", ylabel="score, run − pure GP run", xticks=hs, xlim=(-1, 31))
    ax.set_title("Mistakes from both halves of the run add up (80M)")
    ax.legend(loc="upper center")
    finish(fig, ax, out, "5_handover.png", "h = 0: pure GP run (orange) and pure student run (blue). Bands: 95% bootstrap over functions.")


def repeats(stu, which):
    rep, near = [], []
    for d in stu.values():
        K = np.array(d["gp"]["k"] if which == "GP" else d["runs"][which]["k"])
        for i in range(d["n_init"], len(K)):
            m = np.abs(K[:i] - K[i]).max(1).min()
            rep.append(m == 0)
            near.append(m <= 3)
    return np.mean(rep), np.mean(near)


def fig_peak(R, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1.2, 1]})
    names = list(R)
    x = np.arange(len(names))
    for off, key, col, lab in ((-0.17, "student:plain", BLUE, "plain sampling"), (0.17, "student:peak", ORANGE, "move to nearest peak")):
        vals = [boot([r["score"][key] - r["score"]["gp"] for r in R[n][0]]) for n in names]
        m, lo, hi = map(np.array, zip(*vals))
        a.bar(x + off, m, 0.32, color=col, label=lab, zorder=2)
        a.errorbar(x + off, m, yerr=[m - lo, hi - m], fmt="none", ecolor=INK, elinewidth=0.8, capsize=0, zorder=3)
    a.set_xticks(x, names)
    a.set(ylabel="score, student − GP", ylim=(0, 0.62))
    a.set_title("Sampling the peak makes runs worse")
    a.legend(loc="upper center", ncol=2)
    stu = R["80M"][1]
    who = [("GP", TEACHER, "real GP"), ("plain", BLUE, "student, plain"), ("peak", ORANGE, "student, peak")]
    vals = [repeats(stu, w) for w, _, _ in who]
    for j, ((w, col, lab), (rep, near)) in enumerate(zip(who, vals)):
        b.bar([0 + (j - 1) * 0.26, 1 + (j - 1) * 0.26], [rep * 100, near * 100], 0.24, color=col, label=lab, zorder=2)
        for xx, v in ((0 + (j - 1) * 0.26, rep), (1 + (j - 1) * 0.26, near)):
            b.annotate(f"{v * 100:.0f}", (xx, v * 100), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=INK2)
    b.set_xticks([0, 1], ["exact repeat of\nan earlier point", "within 3 steps of\nan earlier point"])
    b.set(ylabel="share of proposals (%)")
    b.set_title("because it repeats points (80M)")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=2.5)
    finish(fig, a, out, "7_peak_decoder.png", "Left: 400 gp functions, whiskers 95% bootstrap. Right: all proposals of the same runs.")


def fig_peak_spread(R, out):
    ref = R["80M"][0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    ceil = [per_k(ref, "gp", "GP", "hit10", k) for k in KS]
    a.plot(KS, ceil, color=TEACHER, ls="--", label="GP itself, hit10")
    a.plot(KS, [per_k(ref, "gp", "student", "peak10", k) for k in KS], color=ORANGE, marker="o", label="student's most likely cell (peak10)")
    a.plot(KS, [per_k(ref, "gp", "student", "hit10", k) for k in KS], color=BLUE, marker="o", label="student's draws (hit10)")
    a.set(xlabel="proposal k", ylabel="share within 10 steps of the target", ylim=(0, 0.9))
    a.set_title("Late on, the peak is right")
    a.legend(loc="lower right")
    for key, ls in (("spread", "-"), ("offset", ":")):
        b.plot(KS, [per_k(ref, "gp", "student", key, k) for k in KS], color=BLUE, ls=ls, marker="o", label=f"student, {key}")
        b.plot(KS, [per_k(ref, "gp", "GP", key, k) for k in KS], color=TEACHER, ls=ls, marker="o", label=f"GP itself, {key}")
    b.set(xlabel="proposal k", ylabel="grid steps (draws within 50 of the target)", ylim=(0, None))
    b.set_title("but the draws are too wide, and early also shifted")
    b.legend(loc="upper right", ncol=2)
    fig.tight_layout(w_pad=2.5)
    finish(fig, a, out, "6_peak_and_spread.png", "80M, next point on GP histories. Offset: distance of the draws' mean from the target. Spread: their RMS distance from that mean.")


def val_curve(path):
    pts = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"iter (\d+): val loss ([\d.]+)", Path(path).read_text())]
    s, v = map(np.array, zip(*pts))
    return s * TOKENS_PER_STEP / 1e9, v


def fig_training(C, logs, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    xs = sorted(C)
    vals = [boot([r["score"]["student:plain"] - r["score"]["gp"] for r in C[x][0]]) for x in xs]
    m, lo, hi = map(np.array, zip(*vals))
    a.errorbar(np.array(xs) * 100, m, yerr=[m - lo, hi - m], color=SIZE["80M"], marker="o", elinewidth=0.8, capsize=0)
    a.set(xlabel="share of training (%), 80M, 2.4B tokens", ylabel="score, student − GP", ylim=(0, None), xlim=(20, 105))
    a.set_title("80M: no gain after 60% of training")
    for name, pat in LONG.items():
        f = sorted(glob.glob(str(logs / pat)))
        if not f:
            continue
        t, v = val_curve(f[-1])
        b.plot(t, v, color=SIZE[name], label=f"{name}, 9.6B run")
        label_end(b, t[-1], v[-1], name)
    b.axvline(2.4, color=AXIS, lw=0.8, ls="--")
    b.annotate("2.4B budget", (2.4, b.get_ylim()[1]), xytext=(3, -8), textcoords="offset points", fontsize=7, color=INK2)
    b.set(xlabel="tokens seen (billions)", ylabel="validation loss", xlim=(0, 10.3))
    b.set_title("9.6B runs: 80M overfits, 30M still improves")
    fig.tight_layout(w_pad=2.5)
    finish(fig, a, out, "8_training.png", "Left: 400 gp functions, whiskers 95% bootstrap. Right: logs fetched while both runs were still training; loss over all tokens.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diagnose", type=Path, required=True)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style()
    R = {n: load(a.diagnose, p) for n, p in MODELS.items()}
    C = {x: (R["80M"] if p == MODELS["80M"] else load(a.diagnose, p)) for x, p in CHECKPOINTS.items()}
    fig_gap_over_run(R, a.out)
    fig_concentration(R, a.out)
    fig_own_vs_gp(R, a.out)
    fig_step(R, a.out)
    fig_handover(R, a.out)
    fig_peak(R, a.out)
    fig_peak_spread(R, a.out)
    fig_training(C, a.logs, a.out)


if __name__ == "__main__":
    main()
