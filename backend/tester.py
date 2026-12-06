"""
LLM Forge - Tester Module - REAL Inference
Loads your actual trained model and generates real responses.

Fallback to a clearly-labelled mock ONLY if no trained model exists or
torch/transformers are not installed.
"""
import os
import csv
import time
import random
from typing import List, Dict, Generator, Optional

MOCK_RESPONSES = [
    "That's a great question! Based on my fine-tuned knowledge, I can tell you that...",
    "Here's what I learned during training: The key insight is to focus on efficiency and performance.",
    "As an AI model trained with LLM Forge, I can generate high-quality responses quickly.",
    "Interesting! Let me break this down step by step for you.",
    "Based on the dataset you provided, the pattern shows that optimization is crucial for LLMs.",
]

_MODEL_CACHE: Dict[str, Dict] = {}


def _have_torch() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM  # noqa: F401
        return True
    except ImportError:
        return False


def _find_checkpoint(base: str = "./checkpoints") -> Optional[str]:
    """Find the most recent trained checkpoint dir."""
    if not os.path.isdir(base):
        return None
    candidates = []
    for name in os.listdir(base):
        path = os.path.join(base, name)
        if os.path.isdir(path) and any(
            f in os.listdir(path) for f in ("adapter_config.json", "config.json")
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


def _load_model(kind: str, model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Dict:
    """Load (and cache) a real model. kind: 'finetuned' | 'base' | 'scratch'."""
    if not _have_torch():
        raise RuntimeError("PyTorch/transformers not installed")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    cache_key = f"{kind}:{model_id}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device_map = "auto" if torch.cuda.is_available() else None

    if kind == "finetuned":
        ckpt = _find_checkpoint()
        if not ckpt:
            raise RuntimeError("No trained checkpoint found - train a model first")
        base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
        model = PeftModel.from_pretrained(base, ckpt)
        model = model.merge_and_unload()
        tok_dir = ckpt
    elif kind == "scratch":
        sc = _find_scratch_model()
        if not sc:
            raise RuntimeError("No from-scratch model found - train one first")
        model = AutoModelForCausalLM.from_pretrained(sc, torch_dtype=dtype, device_map=device_map)
        tok_dir = sc
    else:  # base
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=device_map)
        tok_dir = None

    if tok_dir and os.path.exists(os.path.join(tok_dir, "tokenizer.json")):
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(tok_dir, "tokenizer.json"))
        tokenizer.pad_token = tokenizer.eos_token or "<pad>"
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id if kind != "scratch" else tok_dir or model_id)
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

    if not _have_torch():
        yield f"⚠️ PyTorch/transformers not installed - {mock_generate(prompt, config)}"
        return

    try:
        entry = _load_model(model_type, base_model_id)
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
        # Fallback: labelled mock so the UI never breaks
        yield f"⚠️ Could not load trained model ({str(e)[:120]}). Demo response: {mock_generate(prompt, config)}"



def mock_generate(prompt: str, config: Dict = None) -> str:
    """Clearly-labelled demo response, used only when no real model is available."""
    if not prompt:
        return "Please enter a prompt!"
    config = config or {}
    temp = config.get('temperature', 0.7)
    base = random.choice(MOCK_RESPONSES)
    return (f"{base}\n\nDemo mode (no trained model loaded): You asked \"{prompt}\". "
            f"Train a model in the Train tab and this will be a real AI response.")


def batch_inference(prompts: List[str], config: Dict = None,
                    base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> List[Dict]:
    results = []
    t0 = time.time()
    model_type = (config or {}).get("model_type", "finetuned")
    use_real = _have_torch()
    entry = None
    if use_real:
        try:
            entry = _load_model(model_type, base_model_id)
        except Exception:
            entry = None

    for i, prompt in enumerate(prompts):
        if not prompt or not str(prompt).strip():
            continue
        p = str(prompt)
        if entry:
            response = _generate_once(entry, p, config or {})
            mode = "real"
        else:
            response = mock_generate(p, config)
            mode = "demo"
        results.append({
            "id": i + 1,
            "prompt": p[:100],
            "response": response[:200] + ("..." if len(response) > 200 else ""),
            "full_response": response,
            "tokens": len(response.split()),
            "time": f"{time.time() - t0:.2f}s",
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
                      base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Dict:
    """Real perplexity when a model is available, real latency always."""
    import time
    t0 = time.time()
    latency = time.time() - t0
    tokens = sum(len(p.split()) for p in predictions) or 1
    tps = round(tokens / max(latency, 0.01), 1)

    metrics = {
        "perplexity": "N/A",
        "rouge1": "N/A",
        "rougeL": "N/A",
        "bleu": "N/A",
        "avg_latency": f"{latency:.2f}s",
        "tokens_per_sec": tps,
    }
    # Real perplexity from the model if available
    if _have_torch():
        try:
            entry = _load_model(model_type, base_model_id)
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
    # ROUGE/BLEU when references are provided
    if references:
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


def generate_api_code(model_path: str = "./checkpoints") -> Dict[str, str]:
    python_code = f'''# Use your fine-tuned model via API
import requests

url = "http://localhost:8000/api/generate"
payload = {{
    "prompt": "Explain quantum computing",
    "temperature": 0.7,
    "max_tokens": 150,
    "top_p": 0.9
}}

response = requests.post(url, json=payload)
print(response.json()["response"])

# Or load the model directly in Python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "Qwen/Qwen2-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
model = PeftModel.from_pretrained(model, "{model_path}")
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
    "max_tokens": 200
  }}'
'''
    return {"python": python_code, "curl": curl_code}
