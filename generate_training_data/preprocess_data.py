"""Text lines -> litdata blocks of --block_size tokens.
    default          lines joined back to back (as in bbo-pile): no padding, but a block mixes and cuts runs
    --pack           several whole runs per block; the small rest is padding. Train with `packed` (open_optformer/training/packing.py)
    --pad_to_block   one run per block, the rest is padding (data of December; kept to rebuild it)"""
import argparse
import os
import random
import sys
from functools import partial
from pathlib import Path

import litdata as ld
import torch
from litgpt import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_optformer.training.packing import pack  # noqa: E402

CHUNK = 5000                            # lines that are packed together


def padded(ids, block_size, pad_id):
    if len(ids) > block_size:
        raise ValueError(f"sequence of length {len(ids)} exceeds block_size {block_size}")
    return torch.cat([ids, torch.full((block_size - len(ids),), pad_id, dtype=ids.dtype)])


def indexing(line, tokenizer, pad_to_block=False, block_size=None, pad_id=None):
    ids = tokenizer.encode(line)
    return padded(ids, block_size, pad_id) if pad_to_block else ids


def indexing_packed(lines, tokenizer, block_size, pad_id):
    """Yields the blocks of one chunk of lines."""
    start = int(tokenizer.encode("search-space")[0])
    tokens = []
    for line in lines:
        ids = tokenizer.encode(line)
        if int(ids[0]) != start or int((ids == start).sum()) != 1 or int((ids == pad_id).sum()):
            raise ValueError(f"the start token must come first and only once, and no padding may occur: {line[:80]}")
        tokens.append(ids)
    blocks = list(pack(tokens, block_size))
    random.Random(len(lines) + len(tokens[0])).shuffle(blocks)
    for b in blocks:
        yield padded(torch.cat(b), block_size, pad_id)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input_path", default="./")
    ap.add_argument("--output_path", default="./")
    ap.add_argument("--tokenizer_dir", default="./")
    ap.add_argument("--block_size", type=int, default=534, help="tokens per block; the training sequence length + 1")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--pack", action="store_true", help="several whole runs per block")
    mode.add_argument("--pad_to_block", action="store_true", help="one run per block")
    ap.add_argument("--pad_id", type=int, default=None, help="padding token id (default: tokenizer.eos_id)")
    ap.add_argument("--num_workers", type=int, default=4,
                    help="litdata workers (the line list is shared with them; memory grows with the number of workers)")
    args, _ = ap.parse_known_args(argv)

    os.makedirs(args.output_path, exist_ok=True)
    tokenizer = Tokenizer(args.tokenizer_dir)
    pad_id = args.pad_id if args.pad_id is not None else tokenizer.eos_id
    if (args.pack or args.pad_to_block) and (pad_id is None or pad_id < 0):
        raise ValueError(f"invalid pad_id {pad_id}")
    if args.pack:
        fn = partial(indexing_packed, tokenizer=tokenizer, block_size=args.block_size, pad_id=pad_id)
    else:
        fn = partial(indexing, tokenizer=tokenizer, pad_to_block=args.pad_to_block, block_size=args.block_size, pad_id=pad_id)

    for split in ["train", "valid"]:
        out = Path(args.output_path) / split
        os.makedirs(out, exist_ok=True)
        with open(Path(args.input_path) / f"{split}.txt") as file:
            data = [line.rstrip() for line in file]
        print(f"{split}: N={len(data)}")
        if args.pack:
            sample = data[:CHUNK]
            n = sum(len(tokenizer.encode(x)) for x in sample)
            blocks = sum(1 for _ in fn(sample))
            print(f"{split}: {n / (blocks * args.block_size):.1%} of the tokens are not padding; about "
                  f"{blocks * args.block_size * len(data) / len(sample) / 1e9:.2f}B tokens per pass over the data")
            data = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)]
        ld.optimize(
            fn=fn,
            inputs=data,
            output_dir=out,
            num_workers=min(args.num_workers, len(data)),
            chunk_bytes="64MB",
            item_loader=ld.TokensLoader(block_size=args.block_size),
            mode="overwrite",
        )


if __name__ == "__main__":
    main()
