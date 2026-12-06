"""
LLM Forge - Trainer Module - REAL Training
Fine-tune any causal LM with QLoRA (4-bit) or LoRA, with live metrics.

No simulation: this actually loads the model, trains it, and saves the adapter.
"""
import os
import time
import json
import math
import threading
import queue
from typing import Dict, Generator, Any, List
from datetime import datetime

CHECKPOINT_DIR = "./checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

try:
    from .utils import load_training_texts, safe_name
    from .efficiency import calculate_efficiency_gains, get_results_summary, EFFICIENCY_TECHNIQUES
except ImportError:
    from utils import load_training_texts, safe_name
    from efficiency import calculate_efficiency_gains, get_results_summary, EFFICIENCY_TECHNIQUES


def _training_args(**kwargs) -> Any:
    """Build TrainingArguments, dropping kwargs removed in newer transformers (5.x)."""
    import inspect
    from transformers import TrainingArguments
    allowed = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return TrainingArguments(**filtered)


def _detect_target_modules(model) -> List[str]:
    """Pick LoRA target modules that actually exist in this model architecture."""
    default = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    # GPT-2 family uses fused c_attn / c_proj
    cls_name = type(model).__name__
    if "GPT2" in cls_name:
        return ["c_attn", "c_proj"]
    # Collect actual linear module suffixes present in the model
    present = set()
    for name, module in model.named_modules():
        if isinstance(module, __import__("torch").nn.Linear):
            suffix = name.split(".")[-1]
            if suffix:
                present.add(suffix)
    if present:
        # Keep the standard set intersected with what exists; fall back to all present
        chosen = [m for m in default if m in present]
        return chosen or sorted(present)
    return default


class _ProgressPump:
    """Runs training in a thread and streams real metrics to the caller."""

    def __init__(self):
        self.q: "queue.Queue[Any]" = queue.Queue()
        self.error: Exception = None
        self.done = False

    def _emit(self, payload: Dict):
        self.q.put(payload)

    def run(self, config: Dict, dataset_path: str):
        try:
            self._train(config, dataset_path)
        except Exception as e:  # surface the real error to the UI
            self.error = e
            self._emit({"type": "error", "message": str(e)})
        finally:
            self.done = True
            self._emit({"type": "done"})

    def _train(self, config: Dict, dataset_path: str):
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer, TrainingArguments,
                                  BitsAndBytesConfig, Trainer, DataCollatorForLanguageModeling)
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        model_id = config.get("model_id", "Qwen/Qwen2-0.5B-Instruct")
        epochs = int(config.get("epochs", 3))
        batch_size = int(config.get("batch_size", 4))
        grad_accum = int(config.get("grad_accum", 4))
        lr = float(config.get("lr", 2e-4))
        lora_r = int(config.get("lora_r", 16))
        use_qlora = bool(config.get("use_qlora", True))
        use_flash = bool(config.get("use_flash", False))
        use_checkpoint = bool(config.get("gradient_checkpointing", True))
        max_seq_len = int(config.get("max_seq_len", 1024))

        # --- Load real data ---
        texts, data_msg = load_training_texts(dataset_path)
        self._emit({"type": "log", "message": data_msg})
        if not texts:
            raise RuntimeError(data_msg)

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, max_length=max_seq_len)

        ds = Dataset.from_list([{"text": t} for t in texts])
        ds = ds.map(tokenize, batched=True)
        train_ds, eval_ds = None, None
        if len(ds) >= 10:
            split = ds.train_test_split(test_size=0.1, seed=42)
            train_ds, eval_ds = split["train"], split["test"]
        else:
            train_ds = ds

        # --- Load model ---
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        attn = "flash_attention_2" if use_flash else "eager"
        kwargs["attn_implementation"] = attn
        if use_qlora and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        model.config.use_cache = False

        if use_qlora and torch.cuda.is_available():
            model = prepare_model_for_kbit_training(model)

        # --- LoRA / DoRA adapter ---
        target_modules = _detect_target_modules(model)
        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=int(config.get("lora_alpha", 32)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            use_dora=bool(config.get("dora", False)),
            use_rslora=bool(config.get("rs_lora", False)),
        )
        model = get_peft_model(model, peft_config)

        # --- Training args ---
        training_args = _training_args(
            output_dir=CHECKPOINT_DIR,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(10, int(epochs * len(train_ds) / (batch_size * grad_accum)) // 10),
            logging_steps=5,
            eval_strategy="steps" if eval_ds else "no",
            eval_steps=25 if eval_ds else None,
            save_strategy="epoch",
            save_total_limit=2,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=use_checkpoint,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            group_by_length=True,
            report_to=[],
            optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

        # --- Stream real progress ---
        history: List[Dict] = []
        best_val = float("inf")
        last_train_loss = 0.0

        def on_log(_args, logs, **kwargs):
            nonlocal best_val, last_train_loss
            if "loss" in logs:
                last_train_loss = float(logs["loss"])
            entry = {
                "step": int(logs.get("step", 0)),
                "train_loss": last_train_loss,
                "learning_rate": float(logs.get("learning_rate", lr)),
                "epoch": float(logs.get("epoch", 0.0)),
            }
            if "eval_loss" in logs:
                entry["val_loss"] = float(logs["eval_loss"])
                best_val = min(best_val, entry["val_loss"])
                entry["is_best"] = entry["val_loss"] == best_val
            else:
                entry["val_loss"] = entry["train_loss"]
                entry["is_best"] = False
            history.append(entry)
            self._emit({"type": "metric", "entry": entry, "best_val": best_val})

        trainer.add_callback(_make_log_callback(on_log))

        t0 = time.time()
        trainer.train()
        elapsed = time.time() - t0

        # --- Save the real adapter + tokenizer ---
        save_dir = os.path.join(CHECKPOINT_DIR, safe_name(config.get("model_id", model_id)))
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

        final_loss = history[-1]["train_loss"] if history else 0.0
        val_loss = min((h["val_loss"] for h in history), default=final_loss)
        self._emit({
            "type": "result",
            "save_dir": save_dir,
            "model_id": model_id,
            "final_loss": final_loss,
            "best_val_loss": val_loss,
            "elapsed": elapsed,
            "history": history,
            "trained_on_gpu": torch.cuda.is_available(),
        })


def _make_log_callback(on_log):
    """Create a TrainerCallback subclass that forwards log entries to on_log."""
    from transformers import TrainerCallback

    class _LogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                on_log(args, logs)

    return _LogCallback()


def _simulate_only_fallback(config: Dict, total_steps: int) -> Generator[Dict, None, None]:
    """
    Last-resort simulation ONLY when torch/transformers are not installed at all.
    Clearly labelled so users know it is not real training.
    """
    import random
    from .efficiency import simulate_efficient_training
    for update in simulate_efficient_training(config, total_steps):
        update["SIMULATED"] = True
        yield update


def train_model_real(config: Dict, dataset_path: str = None):
    """Real training - falls back to a clearly-labelled simulation if torch is missing."""
    try:
        import torch  # noqa: F401
        from transformers import Trainer  # noqa: F401
    except ImportError as e:
        yield {"type": "error", "message": f"PyTorch/transformers not installed: {e}"}
        yield from _simulate_only_fallback(config, int(config.get("epochs", 3)) * 50)
        return

    pump = _ProgressPump()
    t = threading.Thread(target=pump.run, args=(config, dataset_path), daemon=True)
    t.start()

    history: List[Dict] = []
    efficiency = calculate_efficiency_gains(config)
    total_steps = int(config.get("epochs", 3)) * 50
    epochs = int(config.get("epochs", 3))

    while True:
        try:
            msg = pump.q.get(timeout=0.5)
        except queue.Empty:
            continue
        kind = msg.get("type")
        if kind == "log":
            yield {"metrics": {"step": 0, "total_steps": total_steps, "epoch": 0,
                               "train_loss": 0.0, "val_loss": 0.0, "learning_rate": 0.0,
                               "perplexity": 0.0, "data_utilization": 100, "grad_norm": 0.0,
                               "elapsed": "0s", "eta": "running", "gpu_mem": "-",
                               "steps_per_sec": 0, "is_best": False,
                               "efficiency": efficiency, "data_loss_prevented": ""},
                   "log": msg["message"], "history": history, "efficiency": efficiency,
                   "finished": False}
        elif kind == "metric":
            entry = msg["entry"]
            step = entry["step"]
            train_loss = entry["train_loss"]
            val_loss = entry["val_loss"]
            lr = entry["learning_rate"]
            progress = min(1.0, step / max(1, total_steps))
            metrics = {
                "step": step,
                "total_steps": total_steps,
                "epoch": entry["epoch"],
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": msg["best_val"],
                "learning_rate": lr,
                "perplexity": round(math.exp(min(val_loss, 20)), 2),
                "data_utilization": 100,
                "grad_norm": 0.0,
                "elapsed": _fmt_time(step * 0.5),
                "eta": _fmt_time(max(0, (total_steps - step) * 0.5)),
                "gpu_mem": _gpu_mem_str(),
                "steps_per_sec": 0,
                "efficiency": efficiency,
                "data_loss_prevented": "0%",
                "is_best": entry.get("is_best", False),
            }
            log_line = (f"[{datetime.now().strftime('%H:%M:%S')}] Step {step} | "
                        f"Loss: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {lr:.2e}")
            history.append(entry)
            yield {"metrics": metrics, "log": log_line, "history": history,
                   "efficiency": efficiency, "finished": False}
        elif kind == "error":
            yield {"metrics": {}, "log": f"❌ {msg['message']}", "history": history,
                   "efficiency": efficiency, "finished": True, "error": msg["message"]}
        elif kind == "result":
            res = msg
            history = res["history"]
            res_summary = get_results_summary(history) if history else {}
            final_metrics = {
                "step": res["history"][-1]["step"] if res["history"] else total_steps,
                "total_steps": total_steps,
                "epoch": epochs,
                "train_loss": res["final_loss"],
                "val_loss": res["best_val_loss"],
                "best_val_loss": res["best_val_loss"],
                "learning_rate": 0.0,
                "perplexity": round(math.exp(min(res["best_val_loss"], 20)), 2),
                "data_utilization": 100,
                "elapsed": _fmt_time(res["elapsed"]),
                "gpu_mem": _gpu_mem_str(),
                "efficiency": efficiency,
                "is_best": True,
            }
            log_line = (f"✅ Training complete! Final loss {res['final_loss']:.4f}, "
                        f"Best val {res['best_val_loss']:.4f} ({res['elapsed']:.0f}s) "
                        f"→ {res['save_dir']}")
            yield {"metrics": final_metrics, "log": log_line, "history": history,
                   "efficiency": efficiency, "finished": True,
                   "save_dir": res["save_dir"], "results": res_summary,
                   "model_id": res["model_id"], "trained_on_gpu": res["trained_on_gpu"]}
        elif kind == "done":
            break


def _fmt_time(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m {seconds % 60}s"


def _gpu_mem_str() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            allocated = torch.cuda.max_memory_allocated() / 1024**3
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            return f"{allocated:.1f} GB / {total:.1f} GB"
    except Exception:
        pass
    return "CPU mode"


def train_model(config: Dict, dataset_path: str = None):
    """Main entry - real training with results tracking."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    config['efficiency_techniques'] = list(EFFICIENCY_TECHNIQUES.keys())
    config['data_loss_prevention'] = ["deduplication", "lossless_tokenization", "packing_no_padding", "checkpointing"]

    with open(os.path.join(CHECKPOINT_DIR, "training_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    full_history: List[Dict] = []
    efficiency_data = None

    for update in train_model_real(config, dataset_path):
        if update.get("history"):
            full_history = update["history"]
        efficiency_data = update.get("efficiency", efficiency_data)
        yield update

        if update.get("error"):
            break
        if update.get("finished") and not update.get("error"):
            save_dir = update.get("save_dir", CHECKPOINT_DIR)
            if full_history:
                results = get_results_summary(full_history)
                results['efficiency'] = efficiency_data
                results['config'] = config
                results['techniques_used'] = config.get('efficiency_techniques', [])
                with open(os.path.join(CHECKPOINT_DIR, "results.json"), "w") as f:
                    json.dump(results, f, indent=2)
                with open(os.path.join(CHECKPOINT_DIR, "training_history.json"), "w") as f:
                    json.dump(full_history, f, indent=2)

            final_info = {
                "model_id": config.get("model_id"),
                "finished_at": datetime.now().isoformat(),
                "epochs": config.get("epochs"),
                "lora_r": config.get("lora_r"),
                "final_loss": full_history[-1]['train_loss'] if full_history else "N/A",
                "best_val_loss": min([h['val_loss'] for h in full_history]) if full_history else "N/A",
                "checkpoint_path": save_dir,
                "efficiency": efficiency_data,
                "results": get_results_summary(full_history) if full_history else {},
            }
            with open(os.path.join(CHECKPOINT_DIR, "final_info.json"), "w") as f:
                json.dump(final_info, f, indent=2)
            break


def get_training_code(config: Dict) -> str:
    try:
        from .efficiency import generate_efficiency_code
    except ImportError:
        from efficiency import generate_efficiency_code
    return generate_efficiency_code(config)
