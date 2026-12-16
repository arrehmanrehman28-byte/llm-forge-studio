"""
LLM Forge - Tuner Module - REAL Optuna Tuning
Runs actual (short) training trials to find the best hyperparameters.
"""
import os
import queue
import random
import threading
import time
from typing import Dict, Generator, List

try:
    from .trainer import _detect_target_modules
    from .utils import load_training_texts
except ImportError:
    from trainer import _detect_target_modules
    from utils import load_training_texts


def _training_args(**kwargs) -> Dict:
    """Build TrainingArguments across supported Transformers 4.x releases."""
    import inspect
    from transformers import TrainingArguments

    allowed = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    if "eval_strategy" in kwargs and "eval_strategy" not in allowed and "evaluation_strategy" in allowed:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    filtered = {key: value for key, value in kwargs.items() if key in allowed}
    return TrainingArguments(**filtered)


def _real_trial_loss(params: Dict, base_config: Dict, dataset_path: str, texts=None) -> Dict:
    """Run one short LoRA trial and report measured train/validation loss."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer

    model_id = base_config.get("model_id", "Qwen/Qwen2-0.5B-Instruct")
    local_only = bool(base_config.get("local_only", True))
    if texts is None:
        deduplicate = bool(base_config.get("deduplicate", False))
        if local_only and (not dataset_path or not os.path.isfile(str(dataset_path))):
            raise ValueError("Local-only mode needs a local dataset file for tuning.")
        if dataset_path and os.path.isfile(str(dataset_path)):
            texts, _ = load_training_texts(
                file_path=str(dataset_path),
                deduplicate=deduplicate,
                max_examples=256,
                local_only=local_only,
            )
        else:
            texts, _ = load_training_texts(
                hf_dataset_name=dataset_path,
                deduplicate=deduplicate,
                max_examples=256,
                local_only=local_only,
            )
    if not texts:
        raise RuntimeError("The tuning dataset did not contain usable text.")

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token

    raw = Dataset.from_dict({"text": texts})
    validation_split = min(max(float(base_config.get("validation_split", 0.1)), 0.0), 0.5)
    train_raw, eval_raw = raw, None
    if len(raw) >= 2 and validation_split > 0:
        split = raw.train_test_split(test_size=validation_split, seed=42)
        train_raw, eval_raw = split["train"], split["test"]

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256)

    def encode(dataset):
        return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)

    train_data = encode(train_raw)
    eval_data = encode(eval_raw) if eval_raw is not None else None
    has_cuda = torch.cuda.is_available()
    supports_bf16 = has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    dtype = torch.bfloat16 if supports_bf16 else (torch.float16 if has_cuda else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if has_cuda else None,
        local_files_only=local_only,
    )
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False

    model = get_peft_model(
        model,
        LoraConfig(
            r=int(params.get("lora_r", 16)),
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_detect_target_modules(model),
        ),
    )
    trial_id = f"./checkpoints/tune_{int(time.time() * 1000)}"
    args = _training_args(
        output_dir=trial_id,
        num_train_epochs=int(params.get("epochs", 1)),
        per_device_train_batch_size=int(params.get("batch_size", 1)),
        gradient_accumulation_steps=1,
        learning_rate=float(params.get("lr", 2e-4)),
        logging_steps=10,
        eval_strategy="epoch" if eval_data is not None else "no",
        save_strategy="no",
        report_to=[],
        bf16=supports_bf16,
        fp16=has_cuda and not supports_bf16,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    train_losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    if not train_losses:
        raise RuntimeError("The trial completed without reporting a training loss.")
    train_loss = float(train_losses[-1])
    if eval_data is not None:
        evaluation = trainer.evaluate()
        if "eval_loss" in evaluation:
            val_loss = float(evaluation["eval_loss"])
            return {"objective": val_loss, "train_loss": train_loss, "val_loss": val_loss}
    return {"objective": train_loss, "train_loss": train_loss, "val_loss": None}


def run_tuning_real(search_space: Dict, n_trials: int, base_config: Dict = None, dataset_path: str = None):
    """REAL Optuna tuning - each trial trains for real."""
    try:
        import optuna
    except ImportError:
        yield from _simulate_tuning(search_space, n_trials)
        return

    base_config = base_config or {}
    dataset_path = dataset_path or base_config.get("dataset_path")
    if not dataset_path:
        yield from _simulate_tuning(search_space, n_trials)
        return

    local_only = bool(base_config.get("local_only", True))
    if local_only and not os.path.isfile(str(dataset_path)):
        raise ValueError("Local-only mode needs a local dataset file for tuning.")

    deduplicate = bool(base_config.get("deduplicate", False))
    if os.path.isfile(str(dataset_path)):
        texts, data_message = load_training_texts(
            file_path=str(dataset_path),
            deduplicate=deduplicate,
            max_examples=256,
            local_only=local_only,
        )
    else:
        texts, data_message = load_training_texts(
            hf_dataset_name=dataset_path,
            deduplicate=deduplicate,
            max_examples=256,
            local_only=local_only,
        )
    if not texts:
        raise RuntimeError(data_message or "The tuning dataset did not contain usable text.")

    trials = []
    best_loss = float("inf")
    best_params: Dict = {}

    def objective(trial):
        params = {}
        if search_space.get('tune_lr'):
            params['lr'] = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
        if search_space.get('tune_lora_r'):
            params['lora_r'] = trial.suggest_categorical('lora_r', [4, 8, 16, 32, 64])
        if search_space.get('tune_batch_size'):
            params['batch_size'] = trial.suggest_categorical('batch_size', [1, 2, 4, 8])
        if search_space.get('tune_epochs'):
            params['epochs'] = trial.suggest_categorical('epochs', [1, 2])
        measured = _real_trial_loss(params, base_config, dataset_path, texts=texts)
        trial.set_user_attr("train_loss", measured["train_loss"])
        trial.set_user_attr("val_loss", measured["val_loss"])
        trial.set_user_attr("objective_source", "validation" if measured["val_loss"] is not None else "training")
        return float(measured["objective"])

    study = optuna.create_study(direction="minimize")
    for trial_number in range(int(n_trials)):
        study.optimize(objective, n_trials=1, show_progress_bar=False)
        trial = study.trials[-1]
        if trial.value is None:
            raise RuntimeError(f"Optuna trial {trial_number + 1} failed: {trial.state.name}")
        loss = float(trial.value)
        is_best = loss < best_loss
        if is_best:
            best_loss = loss
            best_params = dict(trial.params)
        trial_result = {
            "trial": trial.number + 1,
            "params": dict(trial.params),
            "loss": round(loss, 4),
            "train_loss": trial.user_attrs.get("train_loss"),
            "val_loss": trial.user_attrs.get("val_loss"),
            "objective_source": trial.user_attrs.get("objective_source", "training"),
            "is_best": is_best,
            "best_loss": round(best_loss, 4),
        }
        trials.append(trial_result)
        source = trial_result["objective_source"]
        log = (
            f"Trial {trial.number + 1}/{n_trials} | {source.title()} objective: {loss:.4f} | "
            f"Params: {dict(trial.params)} {'NEW BEST' if is_best else ''}"
        )
        yield {
            "trial": trial_result,
            "all_trials": list(trials),
            "best_params": dict(best_params),
            "best_loss": best_loss,
            "log": log,
            "finished": trial_number == int(n_trials) - 1,
        }


def run_tuning(search_space: Dict, n_trials: int = 10, base_config: Dict = None, dataset_path: str = None):
    # Try to run real tuning in a thread so we can stream progress
    if base_config or dataset_path:
        try:
            pump_q: "queue.Queue[Dict]" = queue.Queue()

            def _work():
                try:
                    for upd in run_tuning_real(search_space, n_trials, base_config, dataset_path):
                        pump_q.put(upd)
                except Exception as e:
                    pump_q.put({"error": str(e), "finished": True})
                pump_q.put({"done": True})

            t = threading.Thread(target=_work, daemon=True)
            t.start()
            while True:
                try:
                    msg = pump_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if "done" in msg:
                    break
                if "error" in msg:
                    yield msg
                    return
                yield msg
            return
        except Exception:
            pass
    yield from run_tuning_real(search_space, n_trials, base_config, dataset_path)


def _simulate_tuning(search_space: Dict, n_trials: int) -> Generator[Dict, None, None]:
    """Labelled simulation fallback when optuna/torch are unavailable."""
    trials = []
    best_loss = float('inf')
    best_params: Dict = {}

    for trial in range(1, n_trials + 1):
        params = {}
        if search_space.get('tune_lr'):
            params['lr'] = 10 ** random.uniform(-5, -3)
        if search_space.get('tune_lora_r'):
            params['lora_r'] = random.choice([4, 8, 16, 32, 64])
        if search_space.get('tune_batch_size'):
            params['batch_size'] = random.choice([1, 2, 4, 8])
        if search_space.get('tune_epochs'):
            params['epochs'] = random.choice([1, 2, 3])

        loss = max(0.5, 2.5 + random.uniform(-0.5, 0.8))
        is_best = loss < best_loss
        if is_best:
            best_loss = loss
            best_params = params.copy()
        trial_result = {
            "trial": trial, "params": params, "loss": round(loss, 4),
            "train_loss": None, "val_loss": None,
            "objective_source": "simulated placeholder",
            "is_best": is_best, "best_loss": round(best_loss, 4),
        }
        trials.append(trial_result)
        log = f"Trial {trial}/{n_trials} | Loss: {loss:.4f} | Params: {params} {'🔥 NEW BEST!' if is_best else ''}"
        yield {
            "trial": trial_result, "all_trials": trials, "best_params": best_params,
            "best_loss": best_loss, "log": log, "finished": trial == n_trials,
            "SIMULATED": True,
        }
        time.sleep(0.3)


def generate_tuning_code(
    search_space: Dict,
    n_trials: int,
    base_config: Dict = None,
    dataset_path: str = None,
) -> str:
    # Use this module's actual search pipeline for reproducible training trials.
    config = dict(base_config or {})
    if dataset_path:
        config["dataset_path"] = dataset_path
    return f'''# Reproduce this LLM Forge Studio hyperparameter search.
# Run from the repository root after installing the optional training dependencies.
from backend.tuner import run_tuning

search_space = {search_space!r}
base_config = {config!r}
dataset_path = {dataset_path!r}
n_trials = {int(n_trials)}

for update in run_tuning(search_space, n_trials, base_config=base_config, dataset_path=dataset_path):
    if update.get("error"):
        raise RuntimeError(update["error"])
    if update.get("log"):
        print(update["log"])
    if update.get("SIMULATED"):
        print("Demo placeholders only; these are not model evaluations.")
    if update.get("finished"):
        print(f"Best trial parameters: {{update.get('best_params', {{}})}}")
        break
'''
