"""
LLM Forge - Tester Module - REAL Inference
Loads your actual trained model and generates real responses.

Inference runs locally; strict local-only mode never downloads missing weights and reports unavailable models.
Demo placeholders are returned only when Hub access has been explicitly enabled.
"""
import os
import csv
import json
import time
from typing import List, Dict, Generator, Optional

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

_MODEL_CACHE: Dict[str, Dict] = {}


def _have_torch() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM  # noqa: F401
        return True
    except ImportError:
        return False


def _find_checkpoint(base: str = "./checkpoints") -> Optional[str]:
    """Return an explicit checkpoint or the most recently saved model directory."""
    base = os.path.abspath(os.path.expanduser(base))
    if not os.path.isdir(base):
        return None
    if any(os.path.isfile(os.path.join(base, name)) for name in ("adapter_config.json", "config.json")):
        return base

    candidates = []
    for name in os.listdir(base):
        path = os.path.join(base, name)
        if os.path.isdir(path) and any(
            os.path.isfile(os.path.join(path, f)) for f in ("adapter_config.json", "config.json")
        ):
            candidates.append((os.path.getmtime(path), path))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def _find_scratch_model(base: str = "./scratch_models") -> Optional[str]:
    if not os.path.isdir(base):
        return None
    candidates = []
    for name in os.listdir(base):
        path = os.path.join(base, name)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "config.json")):
            candidates.append((os.path.getmtime(path), path))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def _load_model(kind: str, model_id: str = "Qwen/Qwen2-0.5B-Instruct",
                checkpoint_path: str = None, local_only: bool = True) -> Dict:
    """Load (and cache) a real model. kind: 'finetuned' | 'base' | 'scratch'."""
    if not _have_torch():
        raise RuntimeError("PyTorch/transformers not installed")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    checkpoint_key = os.path.abspath(checkpoint_path) if checkpoint_path else ""
    resolved_checkpoint = None
    if kind == "finetuned":
        resolved_checkpoint = _find_checkpoint(checkpoint_path or "./checkpoints")
        if not resolved_checkpoint:
            raise RuntimeError("No trained checkpoint found - train a model first")
        adapter_config = os.path.join(resolved_checkpoint, "adapter_config.json")
        if os.path.isfile(adapter_config):
            try:
                with open(adapter_config, encoding="utf-8") as file:
                    model_id = json.load(file).get("base_model_name_or_path") or model_id
            except (OSError, json.JSONDecodeError):
                pass
    cache_key = f"{kind}:{model_id}:{checkpoint_key}:local={bool(local_only)}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    has_cuda = torch.cuda.is_available()
    supports_bf16 = has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    dtype = torch.bfloat16 if supports_bf16 else (torch.float16 if has_cuda else torch.float32)
    device_map = "auto" if has_cuda else None

    if kind == "finetuned":
        ckpt = resolved_checkpoint
        if os.path.isfile(os.path.join(ckpt, "adapter_config.json")):
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=device_map,
                local_files_only=local_only,
            )
            model = PeftModel.from_pretrained(base, ckpt)
            model = model.merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                ckpt,
                torch_dtype=dtype,
                device_map=device_map,
                local_files_only=local_only,
            )
        tok_dir = ckpt
    elif kind == "scratch":
        sc = _find_scratch_model()
        if not sc:
            raise RuntimeError("No from-scratch model found - train one first")
        model = AutoModelForCausalLM.from_pretrained(
            sc,
            torch_dtype=dtype,
            device_map=device_map,
            local_files_only=local_only,
        )
        tok_dir = sc
    else:  # base
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device_map,
            local_files_only=local_only,
        )
        tok_dir = None

    if tok_dir and os.path.exists(os.path.join(tok_dir, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(tok_dir, local_files_only=local_only)
    elif tok_dir and os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(tok_dir, "tokenizer.json"))
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or "<pad>"
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id if kind != "scratch" else tok_dir or model_id,
            local_files_only=local_only,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    entry = {"model": model, "tokenizer": tokenizer, "kind": kind, "model_id": model_id}
    _MODEL_CACHE[cache_key] = entry
    return entry


def _format_prompt(tokenizer, message: str, history: List[Dict]) -> str:
    """Build a prompt using the chat template if available, else plain text."""
    try:
        messages = list(history) + [{"role": "user", "content": message}]
        if tokenizer.chat_template:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        pass
    # Fallback: simple formatting
    if history:
        ctx = " ".join(h["content"] for h in history[-4:])
        return f"{ctx}\n{message}"
    return message


def generate_response(prompt: str, config: Dict = None, model_path: str = None,
                      history: List[Dict] = None, model_type: str = "finetuned",
                      base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Generator[str, None, None]:
    """Generate a REAL response from the trained model, streaming tokens."""
    config = config or {}
    max_tokens = int(config.get('max_tokens', 150))
    temperature = float(config.get('temperature', 0.7))
    top_p = float(config.get('top_p', 0.9))
    top_k = int(config.get('top_k', 40))
    rep_penalty = float(config.get('repetition_penalty', 1.1))
    local_only = bool(config.get("local_only", True))

    if not _have_torch():
        if local_only:
            yield (
                "⚠️ Local-only inference is unavailable because PyTorch and Transformers are not installed. "
                "Install the optional ML runtime to generate responses."
            )
        else:
            yield f"⚠️ PyTorch/transformers not installed - {mock_generate(prompt, config)}"
        return

    try:
        entry = _load_model(
            model_type,
            base_model_id,
            model_path,
            local_only=local_only,
        )
        model, tokenizer = entry["model"], entry["tokenizer"]

        import torch
        text = _format_prompt(tokenizer, prompt, history or [])
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        if torch.cuda.is_available():
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

        gen_kwargs = dict(
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.pad_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k,
                              repetition_penalty=rep_penalty)

        with torch.no_grad():
            out = model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        full = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Stream word-by-word so the UI updates progressively
        for word in full.split(" "):
            yield word + " "
            time.sleep(0.02)
    except Exception as e:
        # Never hide a local-only model/cache miss behind a simulated model response.
        if local_only:
            yield (
                "⚠️ Local-only mode could not load this model from a local folder or cache. "
                "Select a local model directory or cache the weights first. "
                f"Details: {str(e)[:160]}"
            )
        else:
            yield f"⚠️ Could not load trained model ({str(e)[:120]}). Demo response: {mock_generate(prompt, config)}"



def mock_generate(prompt: str, config: Dict = None) -> str:
    """Return a notice rather than pretending to generate model output."""
    if not str(prompt or "").strip():
        return "Enter a prompt to continue."
    return (
        "Demo placeholder only: no model was loaded, so this is not an AI-generated answer. "
        "Install the optional ML runtime and select a usable checkpoint to run inference."
    )


def batch_inference(prompts: List[str], config: Dict = None,
                    base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> List[Dict]:
    results = []
    settings = config or {}
    model_type = settings.get("model_type", "finetuned")
    local_only = bool(settings.get("local_only", True))
    use_real = _have_torch()
    entry = None
    load_error = None
    if use_real:
        try:
            entry = _load_model(
                model_type,
                base_model_id,
                settings.get("model_path"),
                local_only=local_only,
            )
        except Exception as exc:
            load_error = str(exc)

    for i, prompt in enumerate(prompts):
        if not prompt or not str(prompt).strip():
            continue
        p = str(prompt)
        item_started = time.perf_counter()
        if entry:
            try:
                response = _generate_once(entry, p, settings)
                mode = "real"
            except Exception as exc:
                if not local_only:
                    raise
                response = (
                    "⚠️ Local-only inference failed; no model response was generated. "
                    f"Details: {str(exc)[:160]}"
                )
                mode = "unavailable"
        elif local_only:
            if not use_real:
                response = (
                    "⚠️ Local-only inference is unavailable because PyTorch and Transformers are not installed. "
                    "Install the optional ML runtime to generate responses."
                )
            else:
                response = (
                    "⚠️ Local-only inference could not load a usable model from the selected local folder or cache. "
                    "Check the model/checkpoint and its dependencies."
                )
                if load_error:
                    response += f" Details: {load_error[:160]}"
            mode = "unavailable"
        else:
            response = mock_generate(p, settings)
            mode = "demo"
        elapsed = time.perf_counter() - item_started
        results.append({
            "id": i + 1,
            "prompt": p[:100],
            "response": response[:200] + ("..." if len(response) > 200 else ""),
            "full_response": response,
            "tokens": len(response.split()),
            "time": f"{elapsed:.2f}s",
            "mode": mode,
        })
    return results


def _generate_once(entry: Dict, prompt: str, config: Dict) -> str:
    import torch
    model, tokenizer = entry["model"], entry["tokenizer"]
    max_tokens = int(config.get('max_tokens', 150))
    temperature = float(config.get('temperature', 0.7))
    top_p = float(config.get('top_p', 0.9))
    text = _format_prompt(tokenizer, prompt, [])
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    gen_kwargs = dict(max_new_tokens=max_tokens, do_sample=temperature > 0,
                      pad_token_id=tokenizer.pad_token_id)
    if temperature > 0:
        gen_kwargs.update(temperature=temperature, top_p=top_p)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def calculate_metrics(predictions: List[str], references: List[str] = None,
                      model_type: str = "finetuned",
                      base_model_id: str = "Qwen/Qwen2-0.5B-Instruct",
                      latencies: List[float] = None,
                      local_only: bool = True) -> Dict:
    """Calculate local metrics; Hub-backed ROUGE/BLEU modules are opt-in with local_only=False."""
    tokens = sum(len(p.split()) for p in predictions)
    elapsed = sum(max(0.0, float(value)) for value in (latencies or []))
    avg_latency = elapsed / len(latencies) if latencies and elapsed > 0 else None
    tokens_per_sec = round(tokens / elapsed, 1) if elapsed > 0 else "N/A"

    metrics = {
        "perplexity": "N/A",
        "rouge1": "N/A",
        "rougeL": "N/A",
        "bleu": "N/A",
        "avg_latency": f"{avg_latency:.2f}s" if avg_latency is not None else "N/A",
        "tokens_per_sec": tokens_per_sec,
    }
    # Real perplexity from the model if available
    if _have_torch():
        try:
            entry = _load_model(model_type, base_model_id, local_only=local_only)
            model, tokenizer = entry["model"], entry["tokenizer"]
            import torch
            losses = []
            with torch.no_grad():
                for pred in predictions[:5]:
                    ids = tokenizer(pred, return_tensors="pt", truncation=True, max_length=256)
                    if torch.cuda.is_available():
                        ids = {k: v.to("cuda") for k, v in ids.items()}
                    out = model(**ids, labels=ids["input_ids"])
                    losses.append(float(out.loss))
            if losses:
                metrics["perplexity"] = round(float(torch.exp(torch.tensor(sum(losses) / len(losses)))), 2)
        except Exception:
            pass
    # Evaluate's metric scripts may be fetched from the Hub, so skip them by default.
    if references and not local_only:
        try:
            import evaluate
            rouge = evaluate.load("rouge")
            bleu = evaluate.load("bleu")
            r = rouge.compute(predictions=predictions, references=references)
            b = bleu.compute(predictions=predictions, references=[[r] for r in references])
            metrics["rouge1"] = round(float(r["rouge1"]), 3)
            metrics["rougeL"] = round(float(r["rougeL"]), 3)
            metrics["bleu"] = round(float(b["bleu"]), 3)
        except Exception:
            pass
    return metrics


def generate_api_code(
    model_path: str = "./checkpoints",
    base_model_id: str = "Qwen/Qwen2-0.5B-Instruct",
    local_only: bool = True,
) -> Dict[str, str]:
    python_code = f'''# Use your fine-tuned model through the local API or load it directly.
import requests

local_only = {bool(local_only)!r}
url = "http://localhost:8000/api/generate"
payload = {{
    "prompt": "Explain quantum computing",
    "temperature": 0.7,
    "max_tokens": 150,
    "top_p": 0.9,
    "local_only": local_only,
}}

response = requests.post(url, json=payload)
print(response.json()["response"])

# Or load the adapter directly in Python. The weights must be local when
# local_only is True; use an approved local path or Hugging Face cache.
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = {base_model_id!r}
tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=local_only)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    device_map="auto",
    local_files_only=local_only,
)
model = PeftModel.from_pretrained(model, {model_path!r})
model = model.merge_and_unload()

inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
'''
    curl_code = f'''curl -X POST http://localhost:8000/api/generate \\\\
  -H "Content-Type: application/json" \\\\
  -d '{{
    "prompt": "Write a Python function to sort a list",
    "temperature": 0.7,
    "max_tokens": 200,
    "local_only": {str(bool(local_only)).lower()}
  }}'
'''
    return {"python": python_code, "curl": curl_code}
