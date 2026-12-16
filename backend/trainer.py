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
    from .efficiency import get_results_summary
except ImportError:
    from utils import load_training_texts, safe_name
    from efficiency import get_results_summary


def _training_args(**kwargs) -> Any:
    """Build TrainingArguments, dropping kwargs removed in newer transformers (5.x)."""
    import inspect
    from transformers import TrainingArguments
    allowed = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    if "eval_strategy" in kwargs and "eval_strategy" not in allowed and "evaluation_strategy" in allowed:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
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
        from datasets import Dataset
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
        )

        model_id = config.get("model_id", "Qwen/Qwen2-0.5B-Instruct")
        epochs = int(config.get("epochs", 3))
        batch_size = int(config.get("batch_size", 1))
        grad_accum = int(config.get("grad_accum", 4))
        learning_rate = float(config.get("lr", 2e-4))
        use_lora = bool(config.get("use_lora", True))
        use_qlora = bool(config.get("use_qlora", False))
        use_packing = bool(config.get("packing", False))
        use_flash = bool(config.get("use_flash", False))
        use_checkpoint = bool(config.get("gradient_checkpointing", True))
        max_seq_len = max(8, int(config.get("max_seq_len", 1024)))
        local_only = bool(config.get("local_only", True))

        if use_qlora and not use_lora:
            raise ValueError("QLoRA needs LoRA adapters. Select LoRA or disable QLoRA.")

        has_cuda = torch.cuda.is_available()
        supports_bf16 = has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        precision = str(config.get("precision", "auto")).lower()
        if precision == "auto":
            use_bf16 = supports_bf16
            use_fp16 = has_cuda and not supports_bf16
        elif precision == "bf16":
            if not supports_bf16:
                raise ValueError("BF16 was selected, but this GPU does not report BF16 support.")
            use_bf16, use_fp16 = True, False
        elif precision == "fp16":
            if not has_cuda:
                raise ValueError("FP16 training requires a CUDA GPU. Select Auto or FP32 on CPU.")
            use_bf16, use_fp16 = False, True
        elif precision in ("fp32", "float32"):
            use_bf16, use_fp16 = False, False
        else:
            raise ValueError("Precision must be one of: auto, fp16, bf16, fp32.")
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else torch.float32)

        if use_qlora and not has_cuda:
            raise ValueError("4-bit QLoRA requires a CUDA GPU and bitsandbytes. Use LoRA or FP32 on CPU.")
        if use_flash and not has_cuda:
            raise ValueError("Flash Attention 2 requires a supported CUDA GPU and flash-attn installation.")

        deduplicate = bool(config.get("deduplicate", False))
        if local_only and (not dataset_path or not os.path.isfile(str(dataset_path))):
            raise ValueError("Local-only mode needs a local dataset file. Upload or select a local CSV, JSONL, JSON, or TXT file.")
        if dataset_path and os.path.isfile(str(dataset_path)):
            texts, data_msg = load_training_texts(
                file_path=str(dataset_path),
                deduplicate=deduplicate,
                local_only=local_only,
            )
        else:
            texts, data_msg = load_training_texts(
                hf_dataset_name=dataset_path,
                deduplicate=deduplicate,
                local_only=local_only,
            )
        self._emit({"type": "log", "message": data_msg})
        if not texts:
            raise RuntimeError(data_msg)

        validation_split = float(config.get("validation_split", 0.1))
        validation_split = min(max(validation_split, 0.0), 0.5)
        data = Dataset.from_dict({"text": texts})
        train_data, eval_data = data, None
        if len(data) >= 2 and validation_split > 0:
            split = data.train_test_split(test_size=validation_split, seed=42)
            train_data, eval_data = split["train"], split["test"]

        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
        if tokenizer.pad_token is None:
            if tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

        def tokenize(batch):
            encoded = tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_seq_len,
            )
            input_ids = encoded["input_ids"]
            attention_masks = encoded.get("attention_mask", [[1] * len(ids) for ids in input_ids])
            eos_id = tokenizer.eos_token_id
            if eos_id is not None:
                for ids, mask in zip(input_ids, attention_masks):
                    if ids and ids[-1] != eos_id:
                        if len(ids) >= max_seq_len:
                            ids[-1] = eos_id
                        else:
                            ids.append(eos_id)
                            mask.append(1)
            return {"input_ids": input_ids, "attention_mask": attention_masks}

        def encode(dataset):
            encoded = dataset.map(
                tokenize,
                batched=True,
                batch_size=64,
                remove_columns=dataset.column_names,
                desc="Tokenizing training data",
            )
            if not use_packing:
                return encoded

            def pack(batch):
                token_ids = [token for sequence in batch["input_ids"] for token in sequence]
                attention = [token for sequence in batch["attention_mask"] for token in sequence]
                return {
                    "input_ids": [token_ids[i:i + max_seq_len] for i in range(0, len(token_ids), max_seq_len)],
                    "attention_mask": [attention[i:i + max_seq_len] for i in range(0, len(attention), max_seq_len)],
                }

            return encoded.map(
                pack,
                batched=True,
                batch_size=64,
                remove_columns=encoded.column_names,
                desc="Packing token sequences",
            )

        train_ds = encode(train_data)
        eval_ds = encode(eval_data) if eval_data is not None else None
        if len(train_ds) == 0:
            raise RuntimeError("No training sequences remain after tokenization. Check the dataset and sequence length.")

        model_kwargs: Dict[str, Any] = {"torch_dtype": dtype, "local_files_only": local_only}
        if has_cuda:
            model_kwargs["device_map"] = "auto"
        if use_flash:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        if use_qlora:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )

        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if len(tokenizer) > model.get_input_embeddings().num_embeddings:
            model.resize_token_embeddings(len(tokenizer))
        model.config.use_cache = False

        if use_lora:
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            if use_qlora:
                model = prepare_model_for_kbit_training(model)
            target_modules = _detect_target_modules(model)
            peft_config = LoraConfig(
                r=int(config.get("lora_r", 16)),
                lora_alpha=int(config.get("lora_alpha", 32)),
                lora_dropout=float(config.get("lora_dropout", 0.05)),
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=target_modules,
                use_dora=bool(config.get("dora", False)),
                use_rslora=bool(config.get("rs_lora", False)),
            )
            model = get_peft_model(model, peft_config)
            if use_checkpoint and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        optimizer = str(config.get("optimizer", "auto")).lower()
        if optimizer == "auto":
            optimizer = "paged_adamw_8bit" if use_qlora else "adamw_torch"
        if optimizer in ("adamw_8bit", "paged_adamw_8bit") and not has_cuda:
            raise ValueError(f"{optimizer} requires a CUDA GPU and bitsandbytes. Choose adamw_torch on CPU.")
        supported_optimizers = {"adamw_torch", "adamw_8bit", "paged_adamw_8bit"}
        if optimizer not in supported_optimizers:
            raise ValueError(f"Unsupported optimizer: {optimizer}")

        training_kwargs: Dict[str, Any] = {
            "output_dir": CHECKPOINT_DIR,
            "num_train_epochs": epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": float(config.get("warmup_ratio", 0.03)),
            "logging_steps": int(config.get("logging_steps", 5)),
            "eval_strategy": "epoch" if eval_ds is not None else "no",
            "save_strategy": "epoch",
            "save_total_limit": 2,
            "bf16": use_bf16,
            "fp16": use_fp16,
            "gradient_checkpointing": use_checkpoint,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "group_by_length": not use_packing,
            "report_to": [],
            "optim": optimizer,
            "remove_unused_columns": False,
        }
        if eval_ds is not None:
            # Matching epoch evaluation/save strategies lets Trainer preserve and
            # restore the checkpoint with the best held-out loss at run end.
            training_kwargs.update(
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
        if bool(config.get("neftune", False)):
            training_kwargs["neftune_noise_alpha"] = float(config.get("neftune_noise_alpha", 5.0))
        training_args = _training_args(**training_kwargs)

        self._emit({
            "type": "log",
            "message": (
                f"Mode: {'QLoRA 4-bit' if use_qlora else 'LoRA adapters' if use_lora else 'full fine-tuning'} | "
                f"Device: {torch.cuda.get_device_name(0) if has_cuda else 'CPU'} | "
                f"Examples: {len(texts)} (train: {len(train_ds)}, eval: {len(eval_ds) if eval_ds is not None else 0})"
            ),
        })
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )
        if bool(config.get("early_stopping", False)):
            if eval_ds is None:
                self._emit({
                    "type": "log",
                    "message": "Early stopping needs a validation split; continuing for the configured epoch count.",
                })
            else:
                from transformers import EarlyStoppingCallback

                patience = max(1, int(config.get("early_stopping_patience", 2)))
                trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=patience))
                self._emit({
                    "type": "log",
                    "message": f"Early stopping enabled: stop after {patience} evaluation epoch(s) without improvement; best validation checkpoint will be restored.",
                })
        elif eval_ds is not None:
            self._emit({
                "type": "log",
                "message": "Validation is enabled; the best checkpoint by eval_loss will be restored at the end.",
            })

        history: List[Dict] = []
        best_val = float("inf")
        last_train_loss = None
        started_at = time.perf_counter()

        def on_log(_args, logs, state=None, **kwargs):
            nonlocal best_val, last_train_loss
            if "loss" in logs:
                last_train_loss = float(logs["loss"])
            step = int(logs.get("step", getattr(state, "global_step", 0)))
            total_steps = int(getattr(state, "max_steps", 0) or 0)
            elapsed = max(0.0, time.perf_counter() - started_at)
            entry: Dict[str, Any] = {
                "step": step,
                "total_steps": total_steps,
                "train_loss": last_train_loss,
                "learning_rate": float(logs.get("learning_rate", learning_rate)),
                "epoch": float(logs.get("epoch", 0.0)),
                "elapsed_seconds": elapsed,
                "steps_per_second": step / elapsed if elapsed > 0 else 0.0,
            }
            if "loss" in logs:
                entry["train_loss"] = float(logs["loss"])
            if "eval_loss" in logs:
                entry["val_loss"] = float(logs["eval_loss"])
                best_val = min(best_val, entry["val_loss"])
                entry["is_best"] = entry["val_loss"] == best_val
            if "grad_norm" in logs:
                entry["grad_norm"] = float(logs["grad_norm"])
            history.append(entry)
            self._emit({"type": "metric", "entry": entry, "best_val": best_val if best_val < float("inf") else None})

        trainer.add_callback(_make_log_callback(on_log))
        trainer.train()
        elapsed = time.perf_counter() - started_at

        save_dir = os.path.join(CHECKPOINT_DIR, safe_name(model_id))
        os.makedirs(save_dir, exist_ok=True)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

        train_losses = [entry["train_loss"] for entry in history if entry.get("train_loss") is not None and math.isfinite(entry["train_loss"])]
        val_losses = [entry["val_loss"] for entry in history if "val_loss" in entry]
        self._emit({
            "type": "result",
            "save_dir": save_dir,
            "model_id": model_id,
            "model_mode": "qlora" if use_qlora else "lora" if use_lora else "full_finetune",
            "final_loss": train_losses[-1] if train_losses else None,
            "best_val_loss": min(val_losses) if val_losses else None,
            "elapsed": elapsed,
            "history": history,
            "trained_on_gpu": has_cuda,
            "total_steps": int(getattr(trainer.state, "max_steps", 0) or 0),
            "training_examples": len(texts),
        })


def _make_log_callback(on_log):
    """Create a TrainerCallback subclass that forwards real training state."""
    from transformers import TrainerCallback

    class _LogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                on_log(args, logs, state=state)

    return _LogCallback()


def train_model_real(config: Dict, dataset_path: str = None):
    """Run real training or return a clear install error if the ML runtime is absent."""
    try:
        import torch  # noqa: F401
        from transformers import Trainer  # noqa: F401
    except ImportError as exc:
        message = (
            f"PyTorch/transformers not installed: {exc}. "
            "Install the optional training stack before starting a real run."
        )
        yield {
            "metrics": {},
            "log": f"❌ {message}",
            "history": [],
            "finished": True,
            "error": message,
        }
        return

    pump = _ProgressPump()
    thread = threading.Thread(target=pump.run, args=(config, dataset_path), daemon=True)
    thread.start()
    history: List[Dict] = []
    epochs = int(config.get("epochs", 3))

    while True:
        try:
            message = pump.q.get(timeout=0.5)
        except queue.Empty:
            continue

        kind = message.get("type")
        if kind == "log":
            yield {
                "metrics": {},
                "log": message["message"],
                "history": history,
                "finished": False,
            }
        elif kind == "metric":
            entry = message["entry"]
            history.append(entry)
            step = int(entry.get("step", 0))
            total_steps = int(entry.get("total_steps", 0))
            speed = float(entry.get("steps_per_second", 0.0))
            elapsed = float(entry.get("elapsed_seconds", 0.0))
            eta_seconds = (total_steps - step) / speed if speed > 0 and total_steps > step else None
            metrics = {
                "step": step,
                "total_steps": total_steps,
                "epoch": entry.get("epoch", 0.0),
                "train_loss": entry.get("train_loss"),
                "learning_rate": entry.get("learning_rate"),
                "elapsed": _fmt_time(elapsed),
                "eta": _fmt_time(eta_seconds) if eta_seconds is not None else "Estimating",
                "gpu_mem": _gpu_mem_str(),
                "steps_per_sec": round(speed, 3),
                "is_best": bool(entry.get("is_best", False)),
            }
            if "val_loss" in entry:
                metrics["val_loss"] = entry["val_loss"]
                metrics["best_val_loss"] = message.get("best_val")
                metrics["perplexity"] = round(math.exp(min(entry["val_loss"], 20)), 2)
            if "grad_norm" in entry:
                metrics["grad_norm"] = entry["grad_norm"]

            loss_text = f"train loss {entry['train_loss']:.4f}" if entry.get("train_loss") is not None else "evaluation update"
            if "val_loss" in entry:
                loss_text += f" | val loss {entry['val_loss']:.4f}"
            log_line = (
                f"[{datetime.now().strftime('%H:%M:%S')}] Step {step}/{total_steps or '?'} | "
                f"{loss_text} | LR {entry.get('learning_rate', 0.0):.2e}"
            )
            yield {"metrics": metrics, "log": log_line, "history": history, "finished": False}
        elif kind == "error":
            yield {
                "metrics": {},
                "log": f"❌ {message['message']}",
                "history": history,
                "finished": True,
                "error": message["message"],
            }
        elif kind == "result":
            result = message
            history = result["history"]
            summary = get_results_summary(history) if history else {}
            last_entry = history[-1] if history else {}
            step = int(last_entry.get("step", result.get("total_steps", 0)))
            total_steps = int(result.get("total_steps", 0))
            final_metrics = {
                "step": step,
                "total_steps": total_steps,
                "epoch": epochs,
                "train_loss": result.get("final_loss"),
                "elapsed": _fmt_time(result["elapsed"]),
                "gpu_mem": _gpu_mem_str(),
                "is_best": True,
            }
            if result.get("best_val_loss") is not None:
                final_metrics["val_loss"] = result["best_val_loss"]
                final_metrics["best_val_loss"] = result["best_val_loss"]
                final_metrics["perplexity"] = round(math.exp(min(result["best_val_loss"], 20)), 2)
            mode = result.get("model_mode", "fine_tuned")
            final_loss = result.get("final_loss")
            loss_text = f"final train loss {final_loss:.4f}" if final_loss is not None else "training finished"
            if result.get("best_val_loss") is not None:
                loss_text += f", best validation loss {result['best_val_loss']:.4f}"
            log_line = f"✅ Training complete ({mode}): {loss_text} → {result['save_dir']}"
            yield {
                "metrics": final_metrics,
                "log": log_line,
                "history": history,
                "finished": True,
                "save_dir": result["save_dir"],
                "results": summary,
                "model_id": result["model_id"],
                "model_mode": mode,
                "trained_on_gpu": result["trained_on_gpu"],
                "training_examples": result["training_examples"],
            }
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
    """Run the selected training mode and persist observed run results before completion."""
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    config = dict(config)
    dataset_path = dataset_path or config.get("dataset_path")
    config["dataset_path"] = dataset_path

    with open(os.path.join(CHECKPOINT_DIR, "training_config.json"), "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    full_history: List[Dict] = []
    for update in train_model_real(config, dataset_path):
        if update.get("history") is not None:
            full_history = update["history"]

        if update.get("error"):
            yield update
            break

        if update.get("finished"):
            save_dir = update.get("save_dir")
            if save_dir:
                summary = get_results_summary(full_history) if full_history else {}
                results = {
                    **summary,
                    "model_id": update.get("model_id", config.get("model_id")),
                    "model_mode": update.get("model_mode"),
                    "checkpoint_path": save_dir,
                    "config": config,
                }
                if full_history:
                    with open(os.path.join(CHECKPOINT_DIR, "results.json"), "w", encoding="utf-8") as file:
                        json.dump(results, file, indent=2)
                    with open(os.path.join(CHECKPOINT_DIR, "training_history.json"), "w", encoding="utf-8") as file:
                        json.dump(full_history, file, indent=2)

                final_info = {
                    "model_id": update.get("model_id", config.get("model_id")),
                    "model_mode": update.get("model_mode"),
                    "finished_at": datetime.now().isoformat(),
                    "epochs": config.get("epochs"),
                    "lora_r": config.get("lora_r") if config.get("use_lora") else None,
                    "final_loss": summary.get("final_loss"),
                    "best_val_loss": summary.get("best_val_loss"),
                    "checkpoint_path": save_dir,
                    "training_examples": update.get("training_examples"),
                    "results": summary,
                }
                with open(os.path.join(CHECKPOINT_DIR, "final_info.json"), "w", encoding="utf-8") as file:
                    json.dump(final_info, file, indent=2)
            yield update
            break

        yield update


def get_training_code(config: Dict) -> str:
    """Return an executable script that uses the same tested training pipeline."""
    lines = [
        "# Generated by LLM Forge Studio. Install the optional ML stack first.",
        "from backend.trainer import train_model",
        "",
        f"config = {config!r}",
        "dataset_path = config.get('dataset_path')",
        "",
        "for update in train_model(config, dataset_path):",
        "    if update.get('log'):",
        "        print(update['log'])",
        "    if update.get('error'):",
        "        raise RuntimeError(update['error'])",
        "    if update.get('finished'):",
        "        print(f\"Saved checkpoint: {update.get('save_dir')}\")",
        "        break",
    ]
    return "\n".join(lines)
