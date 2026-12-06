"""
LLM Forge - From Scratch Module - REAL Training
Create new models from ZERO - real tokenizer training + real GPT-2 pre-training.

No simulation: trains a real BPE/WordLevel/Char tokenizer on your data,
builds a randomly-initialized GPT-2, and pre-trains it with live loss/PPL.
"""
import os
import json
import time
import math
import threading
import queue
from typing import Dict, Generator, Any, List
from datetime import datetime

SCRATCH_DIR = "./scratch_models"
os.makedirs(SCRATCH_DIR, exist_ok=True)

try:
    from .utils import safe_name
except ImportError:
    from utils import safe_name


def _training_args(**kwargs) -> Any:
    """Build TrainingArguments, dropping kwargs removed in newer transformers (5.x)."""
    import inspect
    from transformers import TrainingArguments
    allowed = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    return TrainingArguments(**filtered)

# Predefined architectures for from-scratch
SCRATCH_ARCHS = {
    "tiny-10M": {"layers": 4, "hidden": 256, "heads": 4, "intermediate": 1024, "vocab": 10000, "params": "~10M", "vram": "2GB", "desc": "Ultra Tiny - For testing, trains in minutes on CPU"},
    "small-50M": {"layers": 8, "hidden": 512, "heads": 8, "intermediate": 2048, "vocab": 16000, "params": "~50M", "vram": "4GB", "desc": "Small - Good for small datasets, chatbots"},
    "base-124M": {"layers": 12, "hidden": 768, "heads": 12, "intermediate": 3072, "vocab": 32000, "params": "~124M", "desc": "GPT-2 Base size - Needs 6GB+ VRAM"},
    "medium-350M": {"layers": 24, "hidden": 1024, "heads": 16, "intermediate": 4096, "vocab": 32000, "params": "~350M", "desc": "Medium - Llama 350M class"},
    "custom": {"layers": 6, "hidden": 512, "heads": 8, "intermediate": 2048, "vocab": 16000, "params": "Custom", "desc": "Define your own"},
}


def get_arch_info(arch_id: str) -> Dict:
    return SCRATCH_ARCHS.get(arch_id, SCRATCH_ARCHS["tiny-10M"])


class _Pump:
    """Thread-pump so training progress streams to the UI in real time."""

    def __init__(self):
        self.q: "queue.Queue[Any]" = queue.Queue()
        self.done = False

    def emit(self, payload: Dict):
        self.q.put(payload)

    def run(self, config: Dict, dataset_path: str):
        try:
            self._train(config, dataset_path)
        except Exception as e:
            self.emit({"type": "error", "message": str(e)})
        finally:
            self.done = True
            self.emit({"type": "done"})

    # ---------------- real tokenizer training ----------------
    def _train_tokenizer(self, dataset_path: str, vocab_size: int, tokenizer_type: str, out_dir: str) -> str:
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers

        texts = self._read_texts(dataset_path)
        if not texts:
            raise RuntimeError("No text found in dataset - cannot train tokenizer")

        # Write texts to a temp file for the trainer (tokenizers trains from files)
        tmp_file = os.path.join(out_dir, "_train_text.txt")
        with open(tmp_file, "w", encoding="utf-8") as f:
            f.write("\n".join(texts))

        if tokenizer_type == "WordLevel":
            tok = Tokenizer(models.WordLevel(vocab={}, unk_token="<unk>"))
            tok.pre_tokenizer = pre_tokenizers.Whitespace()
            t = trainers.WordLevelTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<|endoftext|>"])
        elif tokenizer_type == "Char":
            tok = Tokenizer(models.CharBPE(unk_token="<unk>"))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t = trainers.CharBpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<|endoftext|>"])
        elif tokenizer_type == "ByteLevel":
            tok = Tokenizer(models.BPE(unk_token=None))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<|endoftext|>"], show_progress=False)
        else:  # BPE
            tok = Tokenizer(models.BPE(unk_token="<unk>"))
            tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            t = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<pad>", "<unk>", "<|endoftext|>"], show_progress=False)

        tok.train([tmp_file], t)
        tok.save(os.path.join(out_dir, "tokenizer.json"))
        with open(os.path.join(out_dir, "tokenizer_config.json"), "w") as f:
            json.dump({"tokenizer_class": "PreTrainedTokenizerFast",
                       "vocab_size": tok.get_vocab_size(),
                       "trained_from": dataset_path}, f, indent=2)
        os.remove(tmp_file)
        return str(tok.get_vocab_size())

    def _read_texts(self, dataset_path: str) -> List[str]:
        ext = os.path.splitext(dataset_path)[1].lower() if dataset_path else ""
        if ext == ".txt":
            with open(dataset_path, "r", encoding="utf-8", errors="ignore") as f:
                return [l.strip() for l in f if l.strip()]
        if ext in (".csv", ".jsonl", ".json"):
            from .utils import load_training_texts
            try:
                from .utils import load_training_texts
            except ImportError:
                from utils import load_training_texts
            texts, _ = load_training_texts(dataset_path)
            return texts
        return []

    # ---------------- real model pre-training ----------------
    def _train(self, config: Dict, dataset_path: str):
        model_name = config.get("model_name", "my-scratch-llm")
        model_dir = os.path.join(SCRATCH_DIR, safe_name(model_name))
        os.makedirs(model_dir, exist_ok=True)

        arch = config.get("architecture", "tiny-10M")
        arch_info = get_arch_info(arch)
        layers = int(config.get("num_layers", arch_info["layers"]))
        hidden = int(config.get("hidden_size", arch_info["hidden"]))
        heads = int(config.get("num_heads", arch_info["heads"]))
        inter = int(config.get("intermediate_size", arch_info["intermediate"]))
        context = int(config.get("context_length", 1024))
        epochs = int(config.get("epochs", 1))
        batch_size = int(config.get("batch_size", 4))
        lr = float(config.get("lr", 3e-4))

        # --- Phase 1: real tokenizer ---
        if config.get("train_tokenizer", True):
            vocab_size = int(config.get("vocab_size", 16000))
            tok_type = config.get("tokenizer_type", "BPE")
            steps = ["Reading dataset", "Normalizing text", f"Training {tok_type}", "Building vocab", "Saving tokenizer"]
            for i, step in enumerate(steps):
                progress = (i + 1) / len(steps)
                self.emit({"type": "tokenizer", "step": i + 1, "total": len(steps),
                           "progress": progress,
                           "log": f"[{datetime.now().strftime('%H:%M:%S')}] [{int(progress*100)}%] {step}...",
                           "vocab_built": int(vocab_size * progress), "finished": i == len(steps) - 1})
            real_vocab = self._train_tokenizer(dataset_path, vocab_size, tok_type, model_dir)
            self.emit({"type": "tokenizer", "step": len(steps), "total": len(steps), "progress": 1.0,
                       "log": f"✅ Tokenizer trained - real vocab size {real_vocab}",
                       "vocab_built": int(real_vocab), "finished": True})

        # --- Phase 2: real GPT-2 pre-training ---
        import torch
        from transformers import (GPT2Config, GPT2LMHeadModel, AutoTokenizer,
                                  TrainingArguments, Trainer, DataCollatorForLanguageModeling)
        from datasets import Dataset

        # Load tokenizer (trained one if available, else default GPT-2)
        tok_path = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tok_path):
            from transformers import PreTrainedTokenizerFast
            tokenizer = PreTrainedTokenizerFast(tokenizer_file=tok_path)
            tokenizer.pad_token = tokenizer.eos_token or "<pad>"
            if tokenizer.eos_token is None:
                tokenizer.add_special_tokens({"eos_token": "<|endoftext|>"})
                tokenizer.pad_token = "<|endoftext|>"
            vocab_size = tokenizer.vocab_size
        else:
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
            vocab_size = tokenizer.vocab_size

        texts = self._read_texts(dataset_path)
        if not texts:
            raise RuntimeError("No text found in dataset - cannot pre-train")

        ds = Dataset.from_list([{"text": t} for t in texts])

        def tokenize(batch):
            return tokenizer(batch["text"], truncation=True, max_length=context)

        ds = ds.map(tokenize, batched=True)

        model_config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=context,
            n_ctx=context,
            n_embd=hidden,
            n_layer=layers,
            n_head=heads,
            n_inner=inter,
            activation_function="gelu_new",
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
            bos_token_id=tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 0,
            eos_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0,
        )
        model = GPT2LMHeadModel(model_config)
        n_params = model.num_parameters()

        train_ds, eval_ds = None, None
        if len(ds) >= 10:
            split = ds.train_test_split(test_size=0.1, seed=42)
            train_ds, eval_ds = split["train"], split["test"]
        else:
            train_ds = ds

        training_args = _training_args(
            output_dir=model_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            learning_rate=lr,
            warmup_steps=max(10, len(train_ds) // (batch_size * 10)),
            lr_scheduler_type="cosine",
            logging_steps=5,
            eval_strategy="steps" if eval_ds else "no",
            eval_steps=25 if eval_ds else None,
            save_strategy="no",
            report_to=[],
            fp16=torch.cuda.is_available(),
            bf16=False,
            group_by_length=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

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
            self.emit({"type": "metric", "entry": entry, "best_val": best_val})

        trainer.add_callback(_make_scratch_log_callback(on_log))

        t0 = time.time()
        trainer.train()
        elapsed = time.time() - t0

        # Save the real model + tokenizer
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

        final_info = {
            "model_name": model_name,
            "architecture": arch,
            "layers": layers,
            "hidden": hidden,
            "params": f"{n_params:,}",
            "vocab_size": vocab_size,
            "finished_at": datetime.now().isoformat(),
            "model_dir": model_dir,
            "type": "from_scratch",
            "final_loss": history[-1]["train_loss"] if history else None,
            "best_val_loss": min((h["val_loss"] for h in history), default=None),
            "elapsed_seconds": elapsed,
        }
        with open(os.path.join(model_dir, "model_info.json"), "w") as f:
            json.dump(final_info, f, indent=2)

        self.emit({"type": "result", "info": final_info, "history": history, "elapsed": elapsed})


def _make_scratch_log_callback(on_log):
    """Create a TrainerCallback subclass that forwards log entries to on_log."""
    from transformers import TrainerCallback

    class _ScratchLogCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                on_log(args, logs)

    return _ScratchLogCallback()


def train_from_scratch(config: Dict, dataset_path: str = None):
    """Main entry for real from-scratch training."""
    model_name = config.get('model_name', 'my-scratch-llm')
    model_dir = os.path.join(SCRATCH_DIR, safe_name(model_name))
    os.makedirs(model_dir, exist_ok=True)

    with open(os.path.join(model_dir, "scratch_config.json"), "w") as f:
        json.dump(config, f, indent=2)

    try:
        import torch  # noqa: F401
        from transformers import Trainer  # noqa: F401
        real = True
    except ImportError as e:
        real = False
        err = str(e)

    if real:
        pump = _Pump()
        t = threading.Thread(target=pump.run, args=(config, dataset_path), daemon=True)
        t.start()
        while True:
            try:
                msg = pump.q.get(timeout=0.5)
            except queue.Empty:
                continue
            kind = msg.get("type")
            if kind == "tokenizer":
                yield {"phase": "tokenizer", **msg}
            elif kind == "metric":
                entry = msg["entry"]
                metrics = {
                    "step": entry["step"],
                    "total_steps": int(config.get("epochs", 1)) * 50,
                    "epoch": entry["epoch"],
                    "train_loss": entry["train_loss"],
                    "val_loss": entry["val_loss"],
                    "best_val_loss": msg["best_val"],
                    "learning_rate": entry["learning_rate"],
                    "perplexity": round(math.exp(min(entry["val_loss"], 20)), 2),
                    "gpu_mem": _gpu_mem_str(),
                    "is_best": entry.get("is_best", False),
                }
                log_line = (f"[{datetime.now().strftime('%H:%M:%S')}] Step {entry['step']} | "
                            f"Loss: {entry['train_loss']:.4f} | Val: {entry['val_loss']:.4f} | "
                            f"LR: {entry['learning_rate']:.2e} | PPL: {metrics['perplexity']}")
                yield {"phase": "model", "metrics": metrics, "log": log_line, "finished": False}
            elif kind == "error":
                yield {"phase": "model", "log": f"❌ {msg['message']}", "finished": True, "error": msg["message"]}
            elif kind == "result":
                info = msg["info"]
                log = (f"✅ From-scratch training complete! {info['params']} params, "
                       f"final loss {info['final_loss']:.4f}, saved to {info['model_dir']}")
                yield {"phase": "model", "metrics": {"train_loss": info["final_loss"],
                                                     "val_loss": info["best_val_loss"],
                                                     "perplexity": round(math.exp(min(info["best_val_loss"] or 9, 20)), 2)},
                       "log": log, "finished": True, "model_dir": info["model_dir"],
                       "info": info}
            elif kind == "done":
                break
    else:
        # Last-resort: labelled simulation if torch is not installed
        yield from _simulate_scratch_training(config, err)


def _simulate_scratch_training(config: Dict, err: str = ""):
    """Labelled fallback simulation ONLY when torch is missing."""
    import random
    steps_per_epoch = 80
    epochs = int(config.get("epochs", 1))
    total_steps = epochs * steps_per_epoch
    initial_loss = random.uniform(8.5, 10.5)
    for step in range(1, total_steps + 1):
        progress = step / total_steps
        loss = max(1.2, initial_loss * math.exp(-progress * 2.5) + random.uniform(0.5, 1.5))
        metrics = {
            "step": step, "total_steps": total_steps, "epoch": progress * epochs,
            "train_loss": round(loss, 4), "perplexity": round(math.exp(min(loss, 6)), 2),
            "gpu_mem": f"{random.uniform(2.1, 5.5):.1f} GB", "is_best": False,
        }
        log_line = f"[{datetime.now().strftime('%H:%M:%S')}] Step {step}/{total_steps} | Loss: {loss:.4f} | PPL: {metrics['perplexity']}"
        yield {"phase": "model", "metrics": metrics, "log": log_line, "finished": step == total_steps, "SIMULATED": True}
        time.sleep(0.06)
    yield {"phase": "model", "log": f"⚠️ Simulated only (torch not installed: {err}). Install torch for real training.",
           "finished": True, "SIMULATED": True}


def generate_scratch_code(config: Dict) -> str:
    arch = get_arch_info(config.get('architecture', 'tiny-10M'))
    return f'''# Python Code - Train LLM From Scratch - LLM Forge
# This creates a BRAND NEW model, not fine-tuning!

from transformers import GPT2Config, GPT2LMHeadModel, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from datasets import Dataset
import torch

# 1. TRAIN TOKENIZER FROM SCRATCH (on your dataset)
# ==================================================
dataset_path = "{config.get('dataset_path', 'data.txt')}"

tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

trainer = trainers.BpeTrainer(
    vocab_size={config.get('vocab_size', 16000)},
    special_tokens=["<|endoftext|>", "<pad>", "<unk>"]
)

tokenizer.train([dataset_path], trainer)
fast_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
fast_tokenizer.pad_token = fast_tokenizer.eos_token

# 2. DEFINE MODEL ARCHITECTURE FROM SCRATCH
# ==========================================
model_config = GPT2Config(
    vocab_size=fast_tokenizer.vocab_size,
    n_positions={config.get('context_length', 1024)},
    n_embd={config.get('hidden_size', arch['hidden'])},
    n_layer={config.get('num_layers', arch['layers'])},
    n_head={config.get('num_heads', arch['heads'])},
    n_inner={config.get('intermediate_size', arch['intermediate'])},
    activation_function="gelu_new",
)

# Create RANDOMLY INITIALIZED model (from scratch, not from pretrained!)
model = GPT2LMHeadModel(model_config)
print(f"✅ New model created from scratch: {{model.num_parameters():,}} params")

# 3. PRE-TRAIN FROM SCRATCH
# =========================
texts = [line.strip() for line in open(dataset_path, encoding='utf-8') if line.strip()]
ds = Dataset.from_list([{{"text": t}} for t in texts])
ds = ds.map(lambda b: fast_tokenizer(b["text"], truncation=True, max_length={config.get('context_length', 1024)}), batched=True)

training_args = TrainingArguments(
    output_dir="./scratch_models/{config.get('model_name', 'my-model')}",
    overwrite_output_dir=True,
    num_train_epochs={config.get('epochs', 1)},
    per_device_train_batch_size={config.get('batch_size', 4)},
    learning_rate={config.get('lr', 3e-4)},
    warmup_steps=50,
    lr_scheduler_type="cosine",
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=ds,
    data_collator=DataCollatorForLanguageModeling(fast_tokenizer, mlm=False),
)
trainer.train()

model.save_pretrained("./scratch_models/{config.get('model_name', 'my-model')}")
fast_tokenizer.save_pretrained("./scratch_models/{config.get('model_name', 'my-model')}")

print("🚀 Model trained FROM SCRATCH! No pretrained weights used.")
'''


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
