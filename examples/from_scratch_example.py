"""Train a small language model from random weights through the project backend.

Run from the repository root after installing PyTorch and requirements-training.txt:

    DATASET_PATH=path/to/reviewed-text.csv python examples/from_scratch_example.py

The default tiny architecture is an educational experiment, not a production
foundation model. The bundled sample_data.csv can check the workflow, but cannot
establish model quality.
"""

import os
from pathlib import Path

from backend.scratch import train_from_scratch


def main() -> None:
    dataset_path = os.environ.get("DATASET_PATH", "sample_data.csv")
    if not Path(dataset_path).is_file():
        raise SystemExit(f"Dataset file not found: {dataset_path}")

    config = {
        "model_name": "tiny-from-scratch-example",
        "architecture": "tiny-10M",
        "epochs": 1,
        "batch_size": 1,
        "lr": 3e-4,
        "context_length": 128,
        "vocab_size": 1000,
        "tokenizer_type": "BPE",
        "train_tokenizer": True,
    }

    completed = False
    for update in train_from_scratch(config, dataset_path):
        if update.get("log"):
            print(update["log"])
        if update.get("SIMULATED"):
            raise RuntimeError(
                "The runtime reported a simulation; no model was trained. "
                "Install a compatible PyTorch and training stack first."
            )
        if update.get("error"):
            raise RuntimeError(update["error"])
        if update.get("finished"):
            model_dir = update.get("model_dir")
            if not model_dir:
                raise RuntimeError("Training ended without producing a model checkpoint.")
            print(f"Saved from-scratch model: {model_dir}")
            completed = True

    if not completed:
        raise RuntimeError("Training ended without reporting completion.")


if __name__ == "__main__":
    main()
