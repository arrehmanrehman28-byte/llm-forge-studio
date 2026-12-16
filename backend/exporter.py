"""
LLM Forge - Exporter Module - REAL Export
Exports trained models to SafeTensors, PyTorch, ONNX, GGUF (llama.cpp),
and optionally publishes to the Hub only when local-only mode is disabled.
"""
import os
import json
import time
import shutil
import subprocess
from typing import Dict, List
from datetime import datetime

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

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
                        base_model_id: str = "Qwen/Qwen2-0.5B-Instruct",
                        local_files_only: bool = True) -> Dict:
    """Load the trained model (merged) for export."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    # Find checkpoint dir
    ckpt = checkpoint_path
    if os.path.isdir(checkpoint_path):
        candidates = [
            os.path.join(checkpoint_path, name)
            for name in os.listdir(checkpoint_path)
            if os.path.isdir(os.path.join(checkpoint_path, name))
            and any(
                os.path.exists(os.path.join(checkpoint_path, name, marker))
                for marker in ("adapter_config.json", "config.json")
            )
        ]
        if candidates:
            ckpt = max(candidates, key=os.path.getmtime)

    adapter_config_path = os.path.join(ckpt, "adapter_config.json")
    if os.path.isfile(adapter_config_path):
        try:
            with open(adapter_config_path, encoding="utf-8") as file:
                base_model_id = json.load(file).get("base_model_name_or_path") or base_model_id
        except (OSError, json.JSONDecodeError):
            pass

    if os.path.exists(os.path.join(ckpt, "config.json")) and not os.path.exists(adapter_config_path):
        model = AutoModelForCausalLM.from_pretrained(ckpt, local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(ckpt, local_files_only=local_files_only)
    else:
        has_cuda = torch.cuda.is_available()
        supports_bf16 = has_cuda and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        dtype = torch.bfloat16 if supports_bf16 else (torch.float16 if has_cuda else torch.float32)
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            torch_dtype=dtype,
            device_map="auto" if has_cuda else None,
            local_files_only=local_files_only,
        )
        model = PeftModel.from_pretrained(base, ckpt)
        model = model.merge_and_unload()
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, local_files_only=local_files_only)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return {"model": model, "tokenizer": tokenizer}


def _ensure_llama_cpp(local_only: bool = True) -> str:
    """Return an installed llama.cpp checkout, cloning only when online mode allows it."""
    if os.path.exists(os.path.join(LLAMA_CPP_DIR, "convert_hf_to_gguf.py")):
        return LLAMA_CPP_DIR
    if local_only:
        raise RuntimeError(
            "Local-only mode is on and llama.cpp is not installed locally. "
            "Install/build it before requesting GGUF conversion."
        )
    os.makedirs(LLAMA_CPP_DIR, exist_ok=True)
    print("📦 Cloning llama.cpp for GGUF conversion (one-time)...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", LLAMA_CPP_DIR],
        check=True, capture_output=True, text=True,
    )
    return LLAMA_CPP_DIR


def _convert_gguf(
    model_dir: str,
    outfile: str,
    outtype: str,
    local_only: bool = True,
) -> str:
    """Convert local model weights to GGUF without cloning tools in local-only mode."""
    import sys

    cpp = _ensure_llama_cpp(local_only=local_only)
    converter = os.path.join(cpp, "convert_hf_to_gguf.py")
    if outtype == "f16":
        command = [sys.executable, converter, model_dir, "--outtype", "f16", "--outfile", outfile]
        process = subprocess.run(command, capture_output=True, text=True)
        if process.returncode != 0:
            raise RuntimeError(f"llama.cpp conversion failed: {process.stderr[-400:]}")
        return outfile

    quantizer_candidates = [
        os.environ.get("LLAMA_CPP_QUANTIZE"),
        os.path.join(cpp, "build", "bin", "llama-quantize"),
        os.path.join(cpp, "build", "bin", "quantize"),
        os.path.join(cpp, "llama-quantize"),
        os.path.join(cpp, "quantize"),
    ]
    quantizer = next((candidate for candidate in quantizer_candidates if candidate and os.path.isfile(candidate)), None)
    quantizer = quantizer or shutil.which("llama-quantize") or shutil.which("quantize")
    if not quantizer:
        raise RuntimeError(
            "Q4/Q8 conversion needs the llama.cpp quantizer. Build llama.cpp and set "
            "LLAMA_CPP_QUANTIZE to its llama-quantize executable, or export GGUF F16."
        )

    f16_path = outfile + ".f16.tmp.gguf"
    try:
        conversion = subprocess.run(
            [sys.executable, converter, model_dir, "--outtype", "f16", "--outfile", f16_path],
            capture_output=True,
            text=True,
        )
        if conversion.returncode != 0:
            raise RuntimeError(f"llama.cpp F16 conversion failed: {conversion.stderr[-400:]}")

        quantization_type = {"q4": "Q4_K_M", "q8": "Q8_0"}.get(str(outtype).lower())
        if not quantization_type:
            raise ValueError(f"Unsupported GGUF quantization type: {outtype}")
        process = subprocess.run(
            [quantizer, f16_path, outfile, quantization_type],
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            raise RuntimeError(f"llama.cpp quantization failed: {process.stderr[-400:]}")
    finally:
        if os.path.exists(f16_path):
            os.remove(f16_path)
    return outfile


def export_model(export_config: Dict, checkpoint_path: str = "./checkpoints",
                 base_model_id: str = "Qwen/Qwen2-0.5B-Instruct") -> Dict:
    """REAL export - converts actual weights to the requested formats."""
    results = []
    logs = []

    formats = export_config.get('formats', [])
    local_only = bool(export_config.get("local_only", True))
    model_dir = os.path.join(EXPORT_DIR, "final-model")

    try:
        loaded = _load_trained_model(
            checkpoint_path,
            base_model_id,
            local_files_only=local_only,
        )
        model, tokenizer = loaded["model"], loaded["tokenizer"]
    except Exception as e:
        for fmt in formats:
            results.append({"format": fmt, "status": f"❌ {str(e)[:150]}"})
        logs.append(f"❌ Could not load trained model: {e}")
        return {"results": results, "logs": logs}

    try:
        os.makedirs(model_dir, exist_ok=True)
        model.save_pretrained(model_dir, safe_serialization=True)
        tokenizer.save_pretrained(model_dir)
    except Exception as e:
        logs.append(f"❌ Could not prepare merged export checkpoint: {e}")
        return {"results": [{"format": fmt, "status": f"❌ {str(e)[:150]}"} for fmt in formats], "logs": logs}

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
                outtype = {"gguf_q4": "q4", "gguf_q8": "q8", "gguf_f16": "f16"}[fmt]
                outfile = os.path.join(EXPORT_DIR, f"model-{fmt}.gguf")
                _convert_gguf(model_dir, outfile, outtype, local_only=local_only)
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

    # Hub uploads are explicitly blocked in strict local-only mode.
    if export_config.get("push_to_hub") and local_only:
        results.append({
            "format": "hf_hub",
            "status": "❌ Local-only mode is on; disable it explicitly before uploading to the Hub.",
        })
        logs.append("❌ Skipped Hub upload because local-only mode is enabled.")
    elif export_config.get("push_to_hub"):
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


def generate_export_code(
    export_config: Dict,
    base_model_id: str = "Qwen/Qwen2-0.5B-Instruct",
    checkpoint_path: str = "./checkpoints",
) -> Dict[str, str]:
    """Generate examples that match the selected model and local-only policy."""
    local_only = bool(export_config.get("local_only", True))
    python_code = f'''# Load a fine-tuned checkpoint produced by LLM Forge Studio.
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_id = {base_model_id!r}
checkpoint = Path({checkpoint_path!r})
local_files_only = {local_only!r}
if (checkpoint / "adapter_config.json").exists():
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(base_model_id, local_files_only=local_files_only)
    model = PeftModel.from_pretrained(base, str(checkpoint)).merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=local_files_only)
else:
    model = AutoModelForCausalLM.from_pretrained(str(checkpoint), local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=local_files_only)

model.save_pretrained("./exports/final-model", safe_serialization=True)
tokenizer.save_pretrained("./exports/final-model")
'''
    ollama_code = '''# After creating a GGUF artifact and its Modelfile:
ollama create my-custom-model -f ./exports/Modelfile
ollama run my-custom-model "Write a response to this prompt"
'''
    if local_only:
        hf_code = "# Hub upload is disabled while local-only mode is enabled.\n"
    else:
        hf_code = f'''# Upload only after checking the model license and repository access.
from huggingface_hub import HfApi
import os

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path="./exports/final-model",
    repo_id={export_config.get('hub_model_id', 'username/my-model')!r},
    commit_message="Fine-tuned with LLM Forge Studio",
)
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
