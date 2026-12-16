"""Training metric summaries and optimization metadata for LLM Forge Studio."""
import math
import random
from typing import Any, Dict, List

# Configuration controls available in the training interface. Benefits are not
# predicted here; their effect depends on the selected model, hardware, and data.
EFFICIENCY_TECHNIQUES = {
    "dora": {"name": "DoRA", "desc": "Weight-decomposed adapter option supported by PEFT."},
    "neftune": {"name": "NEFTune", "desc": "Adds configured noise to embeddings during training."},
    "packing": {"name": "Sequence packing", "desc": "Concatenates token sequences to reduce padding."},
    "flash_attn": {"name": "Flash Attention 2", "desc": "Optional attention implementation for compatible CUDA setups."},
    "rs_lora": {"name": "Rank-stabilized LoRA", "desc": "Optional scaling for LoRA adapters."},
    "gradient_checkpointing": {"name": "Gradient checkpointing", "desc": "Trades recomputation for lower activation memory."},
    "8bit_optimizer": {"name": "8-bit optimizer", "desc": "Optional optimizer implementation; hardware and package support required."},
}

DATA_LOSS_PREVENTION = {
    "validation_split": {
        "name": "Validation split",
        "desc": "Holds out part of the dataset when enough examples are available.",
    },
    "checkpointing": {
        "name": "Checkpoint saving",
        "desc": "Training checkpoints follow the selected Trainer save strategy.",
    },
}


def calculate_efficiency_gains(config: Dict) -> Dict[str, Any]:
    """Return configuration and mark hardware/quality projections as unmeasured."""
    enabled = [name for name in EFFICIENCY_TECHNIQUES if config.get(name)]
    return {
        "vram_usage": "Not measured",
        "vram_saved": "Not measured",
        "speed_multiplier": "Not measured",
        "speed_saved": "Not measured",
        "data_efficiency": "Not instrumented",
        "quality_boost": "Not measured",
        "can_train_7b_on": "Check the selected model and device requirements",
        "techniques": enabled,
    }


def simulate_efficient_training(config: Dict, total_steps: int = 100):
    """Yield demo-only synthetic loss curves; no model is loaded or trained."""
    total_steps = max(1, int(total_steps))
    initial_loss = random.uniform(8.0, 10.0) if config.get("type") == "from_scratch" else random.uniform(3.5, 4.5)
    for step in range(1, total_steps + 1):
        progress = step / total_steps
        loss = max(0.8, initial_loss * math.exp(-progress * 1.5) + random.uniform(-0.05, 0.05))
        val_loss = loss + random.uniform(0.05, 0.25)
        yield {
            "step": step,
            "train_loss": round(loss, 4),
            "val_loss": round(val_loss, 4),
            "progress": progress,
            "SIMULATED": True,
        }


def generate_efficiency_code(config: Dict) -> str:
    """Generate code from the real trainer rather than estimating optimization gains."""
    try:
        from .trainer import get_training_code
    except ImportError:
        from trainer import get_training_code
    return get_training_code(config)


def get_results_summary(train_history: List[Dict]) -> Dict[str, Any]:
    """Summarize observed Trainer logs without inventing validation or efficiency metrics."""
    if not train_history:
        return {}

    train_entries = [
        entry for entry in train_history
        if entry.get("train_loss") is not None and math.isfinite(float(entry["train_loss"]))
    ]
    validation_entries = [
        entry for entry in train_history
        if entry.get("val_loss") is not None and math.isfinite(float(entry["val_loss"]))
    ]
    if not train_entries:
        return {}

    initial_loss = float(train_entries[0]["train_loss"])
    final_loss = float(train_entries[-1]["train_loss"])
    best_validation = min(
        (float(entry["val_loss"]) for entry in validation_entries),
        default=None,
    )
    best_entry = (
        min(validation_entries, key=lambda entry: float(entry["val_loss"]))
        if validation_entries
        else min(train_entries, key=lambda entry: float(entry["train_loss"]))
    )
    loss_change = ((initial_loss - final_loss) / abs(initial_loss) * 100) if initial_loss else None
    initial_ppl = math.exp(min(initial_loss, 20))
    final_ppl = math.exp(min(final_loss, 20))
    ppl_change = ((initial_ppl - final_ppl) / initial_ppl * 100) if initial_ppl else None
    grad_norms = [
        float(entry["grad_norm"])
        for entry in train_history
        if entry.get("grad_norm") is not None and math.isfinite(float(entry["grad_norm"]))
    ]

    if validation_entries:
        train_final = float(train_entries[-1]["train_loss"])
        validation_final = float(validation_entries[-1]["val_loss"])
        gap = validation_final - train_final
        overfitting = (
            "Validation loss is notably above training loss; review the run for overfitting"
            if gap > 0.3
            else "No large final train/validation loss gap observed"
        )
    else:
        overfitting = "Not measured (no validation split)"

    return {
        "initial_loss": round(initial_loss, 4),
        "final_loss": round(final_loss, 4),
        "best_val_loss": round(best_validation, 4) if best_validation is not None else None,
        "best_step": best_entry.get("step"),
        "loss_reduction": f"{loss_change:.1f}%" if loss_change is not None else "N/A",
        "initial_ppl": round(initial_ppl, 2),
        "final_ppl": round(final_ppl, 2),
        "ppl_reduction": f"{ppl_change:.1f}%" if ppl_change is not None else "N/A",
        "total_steps": max(int(entry.get("step", 0) or 0) for entry in train_history),
        "data_utilization": "N/A (not instrumented)",
        "avg_grad_norm": round(sum(grad_norms) / len(grad_norms), 4) if grad_norms else "N/A",
        "convergence": "Training loss decreased" if final_loss < initial_loss else "Training loss did not decrease",
        "overfitting": overfitting,
        "validation_available": bool(validation_entries),
    }
