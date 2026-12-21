"""
Checks for the tokenizer (supports both legacy 2D and Stage-1 multi-dimensional exports):
    - round trip encode/decode on --n lines of every export
    - every number 0..999 and every tag of the symbol file is exactly one token
    - prefix boundary concatenation (no token merging across | or INIT into k0,...,k_{d-1}) for every dimension
    - the fixed search-space header always tokenizes identically within each dimension (1 tokenization per dim)
    - tokens per trajectory (mean / p95 / max) per export, split overall + per-dimension + full vs shorter
    - real train tokens, block tokens per epoch, and non-pad fraction per export

    python generate_training_data/check_tokenizer.py --tokenizer_dir tok --symbols tokenizer_symbols_stage1.txt \
        --exports exp/stage1 exp/stage1_noprefix --max_seq_length 1536
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import sentencepiece as spm  # noqa: E402


class Tokenizer:
    """Minimal stand-in for litgpt.Tokenizer on a bare sentencepiece model (no tokenizer_config.json, so litgpt adds
    no BOS either). Avoids importing litgpt -> lightning -> torchmetrics -> torch(vision) for a CPU-only check."""

    def __init__(self, tokenizer_dir):
        self.processor = spm.SentencePieceProcessor(model_file=str(Path(tokenizer_dir) / "tokenizer.model"))
        self.vocab_size = self.processor.vocab_size()

    def encode(self, s, bos=False):
        ids = self.processor.encode(s)
        if bos:
            ids = [self.processor.bos_id()] + ids
        return np.asarray(ids)

    def decode(self, ids):
        return self.processor.decode(list(map(int, ids)))


DIM_SPEC = "{type:UNI,min_value:0.0,max_value:1.0,linear_scale}"
HEADER = f"search-space:{DIM_SPEC}{DIM_SPEC}"


def header_of(dim: int) -> str:
    return "search-space:" + DIM_SPEC * int(dim)


def dim_of_line(line: str) -> int | None:
    if not line.startswith("search-space:"):
        return None
    head = line.split(",algorithm:")[0]
    d = head.count(DIM_SPEC)
    return d if (d > 0 and head == header_of(d)) else None


def n_trials(line: str) -> int:
    return line.count("|")


def _strip_ws(tok: Tokenizer, s: str) -> list[int]:
    return [i for i in tok.encode(s, bos=False).tolist() if tok.processor.id_to_piece(i) != "▁"]


def _check_boundary_for_dim(tok: Tokenizer, dim: int, seps: list[str]) -> list[str]:
    fails = []
    hdr = header_of(dim)
    hist_pt = ",".join(str((12 + 23 * j) % 1000) for j in range(dim))
    test_pts = [
        [0] * dim,
        [5 if j % 2 == 0 else 999 for j in range(dim)],
        [(420 + 77 * j) % 1000 for j in range(dim)],
    ]
    comma_ids = _strip_ws(tok, ",")
    for sep in seps:
        base = f"{hdr},algorithm:BEST,history:{hist_pt}*0{sep}"
        base_ids = tok.encode(base, bos=False).tolist()
        for pt in test_pts:
            want = list(base_ids)
            for j, coord in enumerate(pt):
                if j > 0:
                    want += comma_ids
                want += _strip_ws(tok, str(coord))
            pt_str = ",".join(str(c) for c in pt)
            got = tok.encode(f"{base}{pt_str}", bos=False).tolist()
            if got != want:
                fails.append(f"d={dim}:{sep}{pt_str}")
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer_dir", required=True)
    ap.add_argument("--symbols", required=True)
    ap.add_argument("--exports", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=100, help="lines per export for the round trip")
    ap.add_argument("--sample", type=int, default=20000, help="lines per export for the length statistics")
    ap.add_argument("--max_seq_length", type=int, default=1024)
    args = ap.parse_args(argv)

    tok = Tokenizer(args.tokenizer_dir)
    report, ok = {"vocab_size": tok.vocab_size}, True

    def single(s):
        return len(_strip_ws(tok, s)) == 1

    bad_num = [i for i in range(1000) if not single(str(i))]
    symbols = [l.strip() for l in open(args.symbols) if l.strip() and not l.startswith("#")]
    bad_sym = [s for s in symbols if not single(s)]
    report["numbers_not_single_token"] = bad_num
    report["symbols_not_single_token"] = bad_sym
    ok &= not bad_num and not bad_sym

    eos_id = tok.processor.eos_id()
    rnd = random.Random(0)
    headers_by_dim: dict[int, set[tuple[int, ...]]] = defaultdict(set)
    seen_dims: set[int] = set()

    for d in args.exports:
        eos_found = 0
        lines = [l.split("\t", 1)[0] for l in open(Path(d) / "train.txt", encoding="utf-8").read().splitlines()]   # no json part
        if not lines:
            report[str(d)] = {"lines": 0}
            continue
        sample = rnd.sample(lines, min(args.sample, len(lines)))
        rt_fail = 0
        for line in sample[: args.n]:
            if tok.decode(tok.encode(line, bos=False)) != line:
                rt_fail += 1

        lens_overall: list[int] = []
        lens_by_dim: dict[int, list[int]] = defaultdict(list)
        lens_split: dict[str, list[int]] = {"full": [], "shorter": []}

        for line in sample:
            ids = tok.encode(line, bos=False)
            n = len(ids)
            if eos_id >= 0 and int((ids == eos_id).any()):
                eos_found += 1
            lens_overall.append(n)
            dim = dim_of_line(line)
            if dim is not None:
                seen_dims.add(dim)
                lens_by_dim[dim].append(n)
                head = line.split(",algorithm:")[0]
                headers_by_dim[dim].add(tuple(tok.encode(head, bos=False).tolist()))
                # Full trajectory ends with '|' (prefix lines end with k0,...,k_{d-1})
                is_full = line.endswith("|")
                lens_split["full" if is_full else "shorter"].append(n)
            else:
                lens_split["full" if n_trials(line) >= 50 else "shorter"].append(n)

        def _summarize(v):
            return {"n": len(v), "mean": float(np.mean(v)), "p95": float(np.percentile(v, 95)), "max": int(max(v))}

        stats = {k: _summarize(v) for k, v in lens_split.items() if v}
        stats_by_dim = {f"d{dim}": _summarize(v) for dim, v in sorted(lens_by_dim.items()) if v}
        mean_len = float(np.mean(lens_overall))
        real_total = mean_len * len(lines)
        block_total = int(len(lines) * args.max_seq_length)
        non_pad_frac = real_total / block_total if block_total > 0 else 0.0

        # Also verify valid.txt round-trip & max_seq_length if present
        val_rt_fail, val_eos, val_max = 0, 0, 0
        val_path = Path(d) / "valid.txt"
        if val_path.exists():
            vlines = [l.split("\t", 1)[0] for l in val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            vsample = rnd.sample(vlines, min(args.sample, len(vlines))) if vlines else []
            for line in vsample[: args.n]:
                if tok.decode(tok.encode(line, bos=False)) != line:
                    val_rt_fail += 1
            for line in vsample:
                vids = tok.encode(line, bos=False)
                val_max = max(val_max, len(vids))
                if eos_id >= 0 and int((vids == eos_id).any()):
                    val_eos += 1

        report[str(d)] = {
            "lines": len(lines),
            "roundtrip_failures": rt_fail,
            "eos_in_lines": eos_found,
            "valid_roundtrip_failures": val_rt_fail,
            "valid_eos_in_lines": val_eos,
            "valid_max_tokens": val_max,
            "tokens_per_line": stats,
            "tokens_per_line_by_dim": stats_by_dim,
            "max_tokens": int(max(lens_overall)),
            "train_tokens_est": int(real_total),
            "block_tokens_per_epoch": block_total,
            "non_pad_fraction": round(non_pad_frac, 4),
        }
        ok &= (
            rt_fail == 0
            and eos_found == 0
            and max(lens_overall) <= args.max_seq_length
            and val_rt_fail == 0
            and val_eos == 0
            and val_max <= args.max_seq_length
        )

    # Verify prefix boundary concatenation across all observed dimensions (default d=2 if empty)
    check_dims = sorted(seen_dims) if seen_dims else [2]
    seps = ["|", "INIT"] if "INIT" in symbols else ["|"]
    boundary_fail = []
    for dim in check_dims:
        boundary_fail.extend(_check_boundary_for_dim(tok, dim, seps))
    report["prefix_boundary_failures"] = boundary_fail
    ok &= not boundary_fail

    # Scratchpad (<0>...&) and explicit mode-token (<1>..<4>) boundaries across 2D, 4D, 6D
    scratch_fail = []
    if "INIT" in symbols:
        cases = [
            ("|<0>123,4&56,789", ["|", "<0>", "123", ",", "4", "&", "56", ",", "789"]),
            ("INIT<0>0,999&10,0", ["INIT", "<0>", "0", ",", "999", "&", "10", ",", "0"]),
            ("INIT<2>12,34", ["INIT", "<2>", "12", ",", "34"]),
            ("|<4>0,999", ["|", "<4>", "0", ",", "999"]),
            ("INIT<1><0>12,34&56,78", ["INIT", "<1>", "<0>", "12", ",", "34", "&", "56", ",", "78"]),
            ("|<3><0>1,2,3,4&5,6,7,8", ["|", "<3>", "<0>", "1", ",", "2", ",", "3", ",", "4", "&", "5", ",", "6", ",", "7", ",", "8"]),
            (
                "INIT<1><0>1,2,3,4,5,6&10,20,30,40,50,60",
                ["INIT", "<1>", "<0>", "1", ",", "2", ",", "3", ",", "4", ",", "5", ",", "6", "&", "10", ",", "20", ",", "30", ",", "40", ",", "50", ",", "60"],
            ),
        ]
        for case, want in cases:
            pieces = [tok.processor.id_to_piece(int(i)) for i in tok.encode(case, bos=False)]
            pieces = [x for x in pieces if x != "\u2581"]
            if pieces != want:
                scratch_fail.append({"case": case, "want": want, "pieces": pieces})
    report["scratch_boundary_failures"] = scratch_fail
    ok &= not scratch_fail

    per_dim_hdr = {f"d{dim}": len(toks) for dim, toks in sorted(headers_by_dim.items())}
    report["distinct_header_tokenizations_per_dim"] = per_dim_hdr
    report["distinct_header_tokenizations"] = sum(per_dim_hdr.values())
    ok &= bool(per_dim_hdr) and all(cnt == 1 for cnt in per_dim_hdr.values())

    report["ok"] = bool(ok)
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
