"""
LLM Forge - Exporter Module - REAL Export
Exports your trained model to SafeTensors, PyTorch, ONNX, GGUF (llama.cpp)
and pushes to Hugging Face Hub. No placeholder files.
"""
import os
import json
import time
import shutil
import subprocess
from typing import Dict, List
from datetime import datetime

EXPORT_DIR = "./exports"
os.makedirs(EXPORT_DIR, exist_ok=True)
LLAMA_CPP_DIR = os.environ.get("LLAMA_CPP_DIR", "./llama.cpp")


def get_export_size(format_type: str) -> str:
    """Human-readable size from the actual exported file (if it exists)."""
    for f in os.listdir(EXPORT_DIR) if os.path.isdir(EXPORT_DIR) else []:
        if format_type in f or (format_type == "gguf_q4" and f.endswith(".gguf")):
            path = os.path.join(EXPORT_DIR, f)
            if os.path.exists(path):
                size_mb = os.path.getsize(path) / 1024 / 1024
                return f"{size_mb:.1f} MB"
    return "see file"


def _load_trained_model(checkpoint_path: str = "./checkpoints",
                        base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Dict:
    """Load the trained model (merged) for export."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    # Find checkpoint dir
    ckpt = checkpoint_path
    if os.path.isdir(checkpoint_path):
        candidates = [os.path.join(checkpoint_path, n) for n in os.listdir(checkpoint_path)
                      if os.path.isdir(os.path.join(checkpoint_path, n)) and
                      os.path.exists(os.path.join(checkpoint_path, n, "adapter_config.json"))]
        if candidates:
            ckpt = max(candidates, key=os.path.getmtime)

    if os.path.exists(os.path.join(ckpt, "config.json")) and not os.path.exists(os.path.join(ckpt, "adapter_config.json")):
        model = AutoModelForCausalLM.from_pretrained(ckpt)
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
    else:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype,
                                                    device_map="auto" if torch.cuda.is_available() else None)
        model = PeftModel.from_pretrained(base, ckpt)
        model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return {"model": model, "tokenizer": tokenizer}


def _ensure_llama_cpp() -> str:
    """Ensure a llama.cpp checkout exists for GGUF conversion."""
    if os.path.exists(os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")):
        return LLAMA_CPP_DIR
    os.makedirs(LLAMA_CPP_DIR, exist_ok=True)
    print("📦 Cloning llama.cpp for GGUF conversion (one-time)...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", LLAMA_CPP_DIR],
        check=True, capture_output=True, text=True,
    )
    return LLAMA_CPP_DIR


def _convert_gguf(model_dir: str, outfile: str, outtype: str) -> str:
    """Run llama.cpp's real HF->GGUF converter."""
    cpp = _ensure_llama_cpp()
    cmd = ["python", os.path.join(cpp, "convert_hf_to_gguf.py"), model_dir,
           "--outtype", outtype, "--outfile", outfile]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"llama.cpp conversion failed: {proc.stderr[-400:]}")
    return outfile


def export_model(export_config: Dict, checkpoint_path: str = "./checkpoints",
                 base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Dict:
    """REAL export - converts actual weights to the requested formats."""
    results = []
    logs = []

    formats = export_config.get('formats', [])
    model_dir = os.path.join(EXPORT_DIR, "final-model")

    try:
        loaded = _load_trained_model(checkpoint_path, base_model_id)
        model, tokenizer = loaded["model"], loaded["tokenizer"]
    except Exception as e:
        for fmt in formats:
            results.append({"format": fmt, "status": f"❌ {str(e)[:150]}"})
        logs.append(f"❌ Could not load trained model: {e}")
        return {"results": results, "logs": logs}

    for fmt in formats:
        log = f"[{datetime.now().strftime('%H:%M:%S')}] Exporting to {fmt}..."
        logs.append(log)
        try:
            if fmt in ("safetensors", "pytorch"):
                os.makedirs(model_dir, exist_ok=True)
                if fmt == "safetensors":
                    model.save_pretrained(model_dir, safe_serialization=True)
                    fname = "model.safetensors"
                else:
                    # Save a real PyTorch .bin explicitly (transformers 5.x ignores safe_serialization=False)
                    import torch
                    fname = "pytorch_model.bin"
                    torch.save(model.state_dict(), os.path.join(model_dir, fname))
                tokenizer.save_pretrained(model_dir)
                size = os.path.getsize(os.path.join(model_dir, fname)) / 1024 / 1024
                results.append({"format": fmt, "file": fname, "path": os.path.join(model_dir, fname),
                                "size": f"{size:.1f} MB", "status": "✅ Exported"})
                logs.append(f"✅ {fmt.upper()} exported: {fname} ({size:.1f} MB)")

            elif fmt == "onnx":
                os.makedirs(model_dir, exist_ok=True)
                try:
                    from optimum.exporters.onnx import main_export
                    onnx_dir = os.path.join(EXPORT_DIR, "onnx")
                    main_export(model_dir if os.path.exists(os.path.join(model_dir, "config.json")) else model_dir,
                                onnx_dir, task="text-generation")
                    fname = "model.onnx"
                    size = os.path.getsize(os.path.join(onnx_dir, fname)) / 1024 / 1024
                    results.append({"format": "onnx", "file": fname, "path": os.path.join(onnx_dir, fname),
                                    "size": f"{size:.1f} MB", "status": "✅ Exported"})
                    logs.append(f"✅ ONNX exported ({size:.1f} MB)")
                except ImportError:
                    results.append({"format": "onnx", "status": "❌ optimum not installed (pip install optimum[onnxruntime])"})
                    logs.append("❌ ONNX needs: pip install optimum[onnxruntime]")

            elif fmt in ("gguf_q4", "gguf_q8", "gguf_f16"):
                outtype = {"gguf_q4": "auto", "gguf_q8": "q8_0", "gguf_f16": "f16"}[fmt]
                outfile = os.path.join(EXPORT_DIR, f"model-{fmt}.gguf")
                _convert_gguf(model_dir, outfile, outtype)
                size = os.path.getsize(outfile) / 1024 / 1024
                results.append({"format": fmt, "file": os.path.basename(outfile), "path": outfile,
                                "size": f"{size:.1f} MB", "status": "✅ Exported"})
                logs.append(f"✅ GGUF {outtype} exported: {os.path.basename(outfile)} ({size:.1f} MB)")

            elif fmt == "ollama":
                gguf_file = export_config.get('ollama_gguf', 'model-gguf_q4.gguf')
                if not os.path.exists(os.path.join(EXPORT_DIR, gguf_file)):
                    # pick whatever gguf exists
                    ggufs = [f for f in os.listdir(EXPORT_DIR) if f.endswith(".gguf")] if os.path.isdir(EXPORT_DIR) else []
                    if ggufs:
                        gguf_file = ggufs[0]
                    else:
                        results.append({"format": "ollama", "status": "❌ Export a GGUF first"})
                        logs.append("❌ Ollama needs a GGUF file - export GGUF Q4_K_M first")
                        continue
                modelfile_path = os.path.join(EXPORT_DIR, "Modelfile")
                modelfile_content = f'''FROM ./{gguf_file}

# Generated by LLM Forge Studio
TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 4096

SYSTEM """You are a helpful AI assistant fine-tuned with LLM Forge Studio."""
'''
                with open(modelfile_path, "w") as f:
                    f.write(modelfile_content)
                results.append({"format": "ollama", "file": "Modelfile", "path": modelfile_path,
                                "size": f"{os.path.getsize(modelfile_path)/1024:.1f} KB", "status": "✅ Exported"})
                logs.append(f"✅ Ollama Modelfile created")
        except Exception as e:
            results.append({"format": fmt, "status": f"❌ {str(e)[:150]}"})
            logs.append(f"❌ {fmt} failed: {e}")

    # Real HF Hub push
    if export_config.get('push_to_hub'):
        hub_id = export_config.get('hub_model_id', 'username/my-fine-tuned-model')
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            results.append({"format": "hf_hub", "status": "❌ Set HF_TOKEN env var to push to Hub"})
            logs.append("❌ HF_TOKEN not set - get one from https://huggingface.co/settings/tokens")
        else:
            try:
                from huggingface_hub import HfApi
                api = HfApi(token=token)
                api.upload_folder(folder_path=model_dir, repo_id=hub_id,
                                  commit_message="Fine-tuned with LLM Forge Studio")
                results.append({"format": "hf_hub", "file": hub_id,
                                "path": f"https://huggingface.co/{hub_id}", "status": "✅ Pushed"})
                logs.append(f"✅ Pushed to https://huggingface.co/{hub_id}")
            except Exception as e:
                results.append({"format": "hf_hub", "status": f"❌ {str(e)[:150]}"})
                logs.append(f"❌ Hub push failed: {e}")

    return {"results": results, "logs": logs}


def generate_export_code(export_config: Dict) -> Dict[str, str]:
    formats = export_config.get('formats', [])
    python_code = f'''# Export code - LLM Forge (real)
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

base_model_id = "Qwen/Qwen2-0.5B-Instruct"
checkpoint = "./checkpoints"

model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, checkpoint)
model = model.merge_and_unload()

# Save as SafeTensors
model.save_pretrained("./exports/final-model", safe_serialization=True)
print("✅ Saved as SafeTensors")

# GGUF for Ollama/LM Studio (needs llama.cpp):
# git clone https://github.com/ggml-org/llama.cpp
# python llama.cpp/convert_hf_to_gguf.py ./exports/final-model --outtype q4_k_m --outfile ./exports/model.gguf
'''
    ollama_code = '''# Run with Ollama
ollama create my-custom-model -f ./exports/Modelfile
ollama run my-custom-model "Explain your training data"
'''
    hf_code = f'''# Push to HuggingFace Hub
from huggingface_hub import HfApi

api = HfApi(token="your-hf-token")
api.upload_folder(
    folder_path="./exports/final-model",
    repo_id="{export_config.get('hub_model_id', 'username/my-model')}",
    commit_message="Fine-tuned with LLM Forge Studio"
)
print("✅ Pushed to Hub!")
'''
    return {"python": python_code, "ollama": ollama_code, "hf": hf_code}


def list_exports() -> List[Dict]:
    files = []
    if os.path.exists(EXPORT_DIR):
        for f in os.listdir(EXPORT_DIR):
            path = os.path.join(EXPORT_DIR, f)
            if os.path.isfile(path):
                size = os.path.getsize(path)
                size_str = f"{size/1024:.1f} KB" if size < 1024*1024 else f"{size/1024/1024:.2f} MB"
                files.append({"file": f, "path": path, "size": size_str})
    return files
