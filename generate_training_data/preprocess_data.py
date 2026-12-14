import argparse
import os
from functools import partial
from pathlib import Path

import litdata as ld
import torch
from litgpt import Tokenizer


def indexing(index, tokenizer, pad_to_block=False, block_size=None, pad_id=None):
    ids = tokenizer.encode(index)
    if not pad_to_block:
        return ids
    if len(ids) > block_size:
        raise ValueError(f"sequence of length {len(ids)} exceeds block_size {block_size}")
    if len(ids) < block_size:
        pad = torch.full((block_size - len(ids),), pad_id, dtype=ids.dtype)
        ids = torch.cat([ids, pad])
    return ids


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_path",
        type=str,
        default='./',
        help="",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default='./',
        help="",
    )
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default='./',
        help="",
    )
    parser.add_argument(
        "--block_size",
        type=int,
        default=534,
        help="block size of the TokensLoader used when writing the chunks",
    )
    parser.add_argument(
        "--pad_to_block",
        action="store_true",
        help="right-pad each sequence with eos_id to exact block_size (one trajectory per block, no cross-trajectory bleed)",
    )
    parser.add_argument(
        "--pad_id",
        type=int,
        default=None,
        help="padding token id for --pad_to_block (default: tokenizer.eos_id)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="litdata workers (the line list is shared with them; memory grows with the number of workers)",
    )
    args, _ = parser.parse_known_args()

    os.makedirs(args.output_path, exist_ok=True)
    tokenizer = Tokenizer(args.tokenizer_dir)
    pad_id = args.pad_id if args.pad_id is not None else tokenizer.eos_id
    if args.pad_to_block and (pad_id is None or pad_id < 0):
        raise ValueError(f"invalid pad_id {pad_id} for --pad_to_block")

    tokenize = partial(
        indexing,
        tokenizer=tokenizer,
        pad_to_block=args.pad_to_block,
        block_size=args.block_size,
        pad_id=pad_id,
    )

    for split in ['train', 'valid']:
        os.makedirs(Path(args.output_path) / split, exist_ok=True)
        filename = Path(args.input_path) / f'{split}.txt'
        file = open(filename)
        data = [line.rstrip() for line in file]
        file.close()
        print(split)
        print(f'N={len(data)}')
        print(f'sequence lengths={len(data[0])}')

        # The optimize function writes data in an optimized format.
        ld.optimize(
            fn=tokenize,                   # the function applied to each input
            inputs=data,           # the inputs to the function (here it's a list of numbers)
            output_dir= Path(args.output_path) / split,             # optimized data is stored here
            num_workers=args.num_workers,       # The number of workers on the same machine
            chunk_bytes="64MB",                  # size of each chunk
            item_loader = ld.TokensLoader(block_size=args.block_size),
            mode='overwrite',
        )