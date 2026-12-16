"""Run a real LoRA fine-tuning job through the LLM Forge Studio backend.

Run from the repository root after installing PyTorch and requirements-training.txt:

    DATASET_PATH=path/to/reviewed-data.csv MODEL_ID=organization/model \
        python examples/fine_tune_example.py

If DATASET_PATH is omitted, the six-row sample_data.csv is used only as a
workflow smoke input; it is not suitable for measuring model quality.
"""

import os
from pathlib import Path

from backend.trainer import train_model


def main() -> None:
    dataset_path = os.environ.get("DATASET_PATH", "sample_data.csv")
    if not Path(dataset_path).is_file():
        raise SystemExit(f"Dataset file not found: {dataset_path}")

    config = {
        "model_id": os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-360M"),
        "epochs": 1,
        "batch_size": 1,
        "grad_accum": 1,
        "lr": 2e-4,
        "use_lora": True,
        "use_qlora": False,
        "precision": "auto",
        "optimizer": "adamw_torch",
        "max_seq_len": 256,
        "validation_split": 0.2,
        "gradient_checkpointing": True,
    }

    completed = False
    for update in train_model(config, dataset_path):
        if update.get("log"):
            print(update["log"])
        if update.get("error"):
            raise RuntimeError(update["error"])
        if update.get("finished"):
            checkpoint = update.get("save_dir")
            if not checkpoint:
                raise RuntimeError("Training ended without producing a checkpoint.")
            print(f"Saved LoRA checkpoint: {checkpoint}")
            completed = True

    if not completed:
        raise RuntimeError("Training ended without reporting completion.")


if __name__ == "__main__":
    main()
