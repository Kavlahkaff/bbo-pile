"""A real tokenizer for the tests, trained like the one of the marker data."""
import subprocess
import sys
from pathlib import Path

import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]


def make_tokenizer(d, lines):
    (d / "sample.txt").write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, str(ROOT / "generate_training_data/train_tokenizer.py"), "--input_files", str(d / "sample.txt"),
                    "--output_path", str(d), "--vocab_size", (ROOT / "generate_training_data/vocab_size_marker.txt").read_text().strip(),
                    "--extra_symbols", str(ROOT / "generate_training_data/tokenizer_symbols_marker.txt")], check=True, capture_output=True)
    return spm.SentencePieceProcessor(model_file=str(d / "tokenizer.model"))
