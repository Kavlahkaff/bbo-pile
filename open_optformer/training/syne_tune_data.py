import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
from torch.utils.data import DataLoader

from litgpt.data import DataModule
from litgpt.tokenizer import Tokenizer


@dataclass
class SyneTuneData(DataModule):
    """Loads data using LitData's StreamingDataset given a path to a folder of preprocessed data (chunks)."""

    data_path: Union[str, Path] = Path("data/")
    """The path to the data directory containing the preprocessed chunks for the streaming dataset
    The path can also be a remote path (e.g., s3://). See also ``split_names`` if this path contains subfolders
    for training- and validation splits."""
    split_names: Optional[Tuple[str, str]] = None
    """Optional tuple for names of subfolders for training and validation under ``data_path``. If not provided,
    all data under data_path will be used for training, and the validation dataloader will be identical to the
    train dataloader."""
    seed: int = 42
    """The random seed for shuffling the dataset."""
    num_workers: int = 8
    """How many DataLoader processes to use for loading."""

    batch_size: int = field(init=False, repr=False, default=1)
    seq_length: int = field(init=False, repr=False, default=2048)

    loss_weights: Optional[list] = None
    pad_token_id: Optional[int] = None
    mask_until_token: Optional[str] = None
    mask_until_id: Optional[int] = field(init=False, repr=False, default=None)
    packed: bool = False
    """Blocks hold several whole runs (preprocess_data.py --pack): attention and positions are separate for every run."""
    prefix_loss: str = "all"
    """"last": prefix lines have a loss on their last point only. Needs ``packed``."""
    start_id: Optional[int] = field(init=False, repr=False, default=None)
    bar_id: Optional[int] = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        super().__init__()
        if self.split_names is not None and len(self.split_names) != 2:
            raise ValueError("If provided `split_names` must be a tuple of two strings, for example: ('train', 'val').")

    def connect(
        self, tokenizer: Optional[Tokenizer] = None, batch_size: int = 1, max_seq_length: Optional[int] = None
    ) -> None:
        self.batch_size = batch_size
        self.seq_length = max_seq_length + 1  # Increase by one because we need the next token as well

        self.loss_weights = torch.ones((tokenizer.vocab_size))
        self.mask_until_id = None
        if self.mask_until_token is not None:
            self.mask_until_id = self._single(tokenizer, self.mask_until_token)
        self.bar_id = self._single(tokenizer, "|")
        try:
            self._scratch_ids = {"close_id": self._single(tokenizer, "&"), "open_id": self._single(tokenizer, "<0>")}
            try:
                self._scratch_ids["mode_ids"] = tuple(self._single(tokenizer, f"<{i}>") for i in (1, 2, 3, 4))
            except ValueError:
                pass
        except ValueError:
            self._scratch_ids = {}
        if self.packed:
            self.start_id = int(tokenizer.encode("search-space", bos=False)[0])
        elif self.prefix_loss != "all":
            raise ValueError("prefix_loss needs packed data")
        #self.loss_weights = torch.zeros((tokenizer.vocab_size))
        #for cls in range(1000):
        #    idx = tokenizer.encode(str(cls))
        #    self.loss_weights[idx] = 1.0

    @staticmethod
    def _single(tokenizer: Tokenizer, text: str) -> int:
        """Id of a text that is one token (sentencepiece may put a word boundary first)."""
        ids = [i for i in tokenizer.encode(text, bos=False).tolist()
               if getattr(tokenizer, "processor", None) is None or tokenizer.processor.id_to_piece(i) != "\u2581"]
        if len(ids) != 1:
            raise ValueError(f"{text!r} must be a single token, got {ids}")
        return int(ids[0])

    def scratch_ids(self) -> dict:
        """Ids of the scratchpad brackets <0> and &, for counting the points (packing.count_actions)."""
        return getattr(self, "_scratch_ids", {})

    def masking(self) -> dict:
        """Arguments of packing.mask_targets."""
        return {"pad_token_id": self.pad_token_id, "mask_until_id": self.mask_until_id, "start_id": self.start_id,
                "bar_id": self.bar_id, "prefix_loss": self.prefix_loss}

    def train_dataloader(self) -> DataLoader:
        input_dir = os.path.join(self.data_path, self.split_names[0]) if self.split_names else str(self.data_path)
        return self._dataloader(input_dir=input_dir, train=True)

    def val_dataloader(self) -> DataLoader:
        input_dir = os.path.join(self.data_path, self.split_names[1]) if self.split_names else str(self.data_path)
        return self._dataloader(input_dir=input_dir, train=False)

    def _dataloader(self, input_dir: str, train: bool):
        from litdata.streaming import StreamingDataLoader, StreamingDataset, TokensLoader

        dataset = StreamingDataset(
            input_dir=input_dir,
            item_loader=TokensLoader(block_size=self.seq_length),
            shuffle=train,
            seed=self.seed,
        )
        dataloader = StreamingDataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=train,
            pin_memory=True,
            num_workers=self.num_workers, drop_last=True
        )
        return dataloader