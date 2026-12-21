# `bbo-pile-selection` — In-Context Black-Box Optimizer Selection

New to the project? Start with [`GUIDE.md`](GUIDE.md): concepts, the pipeline step by step, and the reasons behind each design choice.

Autoregressive Qwen3-style transformers (based on [bbo-pile](https://github.com/syne-tune/bbo-pile)) trained on multi-dimensional continuous black-box optimization trajectories to:
1. **Imitate** an orthogonal portfolio of strong BBO teachers on command via prompt tags, and
2. **Select** the best optimization paradigm in-context under a `BEST` tag—evaluated strictly **zero-shot** on all 24 official BBOB functions.

## Validated Stage-1 Design (from Probes `P1–P7`)

- **Orthogonal Teacher Portfolio (`K = 4` + `RS` floor):**
  - `GP_YJ_LOGEI`: Matérn-5/2 MAP GP with Yeo-Johnson output warp, Hvarfner $\sqrt{d}$ lengthscale prior, and analytic `LogEI`.
  - `BOBYQA`: Derivative-free quadratic trust-region interpolation (`Py-BOBYQA`, grid-aligned `rhoend=2e-3`).
  - `TURBO`: Local Yeo-Johnson GP + exact joint Cholesky Thompson sampling + full-state restarts.
  - `NM`: Deduplicated Nelder-Mead simplex search (`dedup=True`, eliminating incumbent-repeat lock-in).
  - `RS`: Uniform random search baseline floor.
- **BBOB-Disjoint Training Corpus (`14` Procedural Families, `0/72` ELA Leakage Warnings):**
  - *GP / TuRBO-leaning (8):* `gp_rff`, `gp_output_warp`, `gp_nonstat`, `gp_additive`, `mlp_prior`, `multibasin_gen`, `periodic_gen`, `symbolic_comp`.
  - *BOBYQA / NM-leaning (6):* `curved_tube_gen`, `aniso_smooth_basin_gen`, `polyhedral_ridge_gen`, `asym_cusp_funnel_gen`, `valley_gen`, `corner_logscale`.
  - **Dimensions & Budgets:** `d ∈ {2, 4, 6}` with `T ∈ {50, 75, 100}` (`340–1,500` tokens/trajectory, noise-free Stage-1A), evaluated strictly zero-shot on all **24 official BBOB functions** (`ioh`).
- **Prompt Encoding & Training Hygiene:**
  - **`log_tokens` + exact inference-matched prefix augmentation:** Keeps all trials on a single comparable monotone log scale (`0` = best, `999` = worst; verified superior to `causal_log` on NM) while removing train-vs-inference `min(y_init)` distribution shift.
  - **`INIT` marker + packed blocks + post-`INIT` loss masking:** several whole runs per block, with attention and positions separate for every run (`open_optformer/training/packing.py`), so there is almost no padding and no cross-trajectory bleed.
  - **`BEST` label:** always the winner of the function family, from the train functions only. Per-function labels made selection worse in all five comparisons (`REPORT.md`, section 4.3).

## Repository Layout

| Directory | Contents |
|---|---|
| `probe/` | Validated Stage-1 continuous landscapes (`STAGE1_FAMILIES` + official BBOB-24), teachers (`STAGE1_OPTS`), 20-D ELA coverage & leakage audit, and Probe `P7` runner/analyzer/plots. |
| `datagen/` | Pure-NumPy GP engine (`gp_np.py`: MAP, Hvarfner prior, Yeo-Johnson, analytic `LogEI`, Cholesky), deterministic SHA-256 seeding (`seed_of`), bootstrap CIs (`check_corpus.py`), and baseline 2D corpus utilities (to be extended for Stage 1). |
| `generate_training_data/` | Export trajectories + inference-matched prefixes (`compile_traces.py`), SentencePiece tokenizer training/checks (`train_tokenizer.py`, `check_tokenizer.py`), and padded LitData packing (`preprocess_data.py`). |
| `open_optformer/` | Prompt serialization (`history.py`: `History`, `log_tokens`, `INIT`) and LitGPT/Lightning Fabric pretraining loop (`training/`). |
| `evaluation/` | GP imitation diagnosis (`diagnose_gp.py`), Shared prompt builder (`prompt.py`), closed-loop GPU rollouts (`rollout.py`), paired bootstrap reporting (`analyze.py`, `compare.py`), and sampling-distribution diagnostics (`match.py`). |
| `configs/` | Qwen3 5M / 30M / 80M templates and config generator (`generate_configs.py`). |
| `slurm/` | Barnard (CPU) and Capella (GPU) SLURM scripts (`env.sh`, `variants.sh`, `submit_probe.sh`, `submit_cpu.sh`, `submit_prepare.sh`, `submit_gpu.sh`, `submit_analyze.sh`, `submit_match.sh`, `submit_temp.sh`). |
| `tst/` | Unit and end-to-end smoke test suite (`python -m pytest -q tst/`). |

## Quick Commands

```bash
# Run unit & smoke tests locally
python -m pytest -q tst/

# Re-run Probe P7 on Barnard (smoke or full)
SMOKE=1 PROBES="P7_gen P7_bal" bash slurm/submit_probe.sh
PROBES="P7_gen P7_bal" bash slurm/submit_probe.sh
```
