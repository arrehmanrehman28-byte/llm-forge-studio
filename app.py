"""LLM Forge Studio: a Gradio workbench for fine-tuning and small scratch models."""
import os
import json
from html import escape

# Keep framework telemetry off; data/model access remains separately controlled below.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import pandas as pd

import gradio as gr

# Backend imports
try:
    from backend.utils import analyze_dataset_preview, get_gpu_info, get_model_info, load_dataset_auto, generate_maker_code, MODEL_DB
    from backend.trainer import get_training_code, train_model
    from backend.tuner import run_tuning, generate_tuning_code
    from backend.tester import generate_response, batch_inference, calculate_metrics, generate_api_code
    from backend.exporter import export_model, generate_export_code, list_exports
    from backend.scratch import train_from_scratch, generate_scratch_code, get_arch_info
except ImportError:
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), 'backend'))
    from utils import analyze_dataset_preview, get_gpu_info, get_model_info, load_dataset_auto, generate_maker_code, MODEL_DB
    from trainer import get_training_code, train_model
    from tuner import run_tuning, generate_tuning_code
    from tester import generate_response, batch_inference, calculate_metrics, generate_api_code
    from exporter import export_model, generate_export_code, list_exports
    from scratch import train_from_scratch, generate_scratch_code, get_arch_info

# === USER-FRIENDLY CSS ===
CSS = """
:root {
  --forge-bg: #0b1020;
  --forge-surface: #111a2d;
  --forge-surface-raised: #16233a;
  --forge-border: #26344b;
  --forge-text: #e6edf7;
  --forge-muted: #91a1b8;
  --forge-accent: #72a7ff;
  --forge-accent-2: #55d6c2;
}
* { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important; }
body { background: var(--forge-bg) !important; color: var(--forge-text) !important; }
.gradio-container {
  max-width: 1480px !important; margin: 0 auto !important; padding: 24px !important;
  background: radial-gradient(ellipse at 8% 0%, rgba(78,136,237,.07), transparent 28%),
              radial-gradient(ellipse at 94% 26%, rgba(85,214,194,.045), transparent 24%), var(--forge-bg) !important;
  background-attachment: fixed !important;
}
.gradio-container .prose, .gradio-container .markdown { color: var(--forge-text) !important; }
.gradio-container code, .gradio-container pre, .gradio-container .cm-content,
.gradio-container .cm-gutters, .gradio-container .code textarea {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace !important;
}
.gradio-container h1, .gradio-container h2, .gradio-container h3 { color: #f4f7fc !important; letter-spacing: -0.025em; }
.header {
  position: relative; overflow: hidden; isolation: isolate;
  background: radial-gradient(ellipse at 82% -20%, rgba(85,214,194,.18), transparent 38%),
              linear-gradient(120deg, #13213a 0%, #111a2d 58%, #15243a 100%);
  border: 1px solid #2c3d57; border-radius: 22px; padding: 30px 34px;
  margin: 0 0 18px; box-shadow: 0 22px 60px rgba(0,0,0,.20);
}
.header h1 { font-size: clamp(28px, 4vw, 40px) !important; line-height: 1.12; font-weight: 760 !important; margin: 0 !important; }
.header p { color: #a9bad1 !important; font-size: 15px !important; margin: 10px 0 0 !important; line-height: 1.6; }
.header-badge { display: inline-flex; align-items: center; gap: 8px; color: #b7c7dd; background: rgba(114,167,255,.08); border: 1px solid rgba(114,167,255,.2); border-radius: 999px; padding: 9px 13px; font-size: 12px; font-weight: 650; white-space: nowrap; }
.card, .card-green, .card-purple {
  background: var(--forge-surface) !important; border: 1px solid var(--forge-border) !important;
  border-radius: 16px !important; padding: 20px !important; color: var(--forge-text) !important;
  box-shadow: 0 8px 26px rgba(0,0,0,.13);
}
.card-green { background: linear-gradient(140deg, rgba(24,60,67,.52), var(--forge-surface)) !important; border-color: rgba(85,214,194,.28) !important; }
.card-purple { background: linear-gradient(140deg, rgba(37,48,83,.72), var(--forge-surface)) !important; border-color: rgba(114,167,255,.28) !important; }
.big-button { background: linear-gradient(120deg, #4e88ed, #586fd4) !important; border: 1px solid rgba(255,255,255,.14) !important; color: white !important; font-weight: 700 !important; border-radius: 12px !important; }
.big-button:hover { filter: brightness(1.08); transform: translateY(-1px); box-shadow: 0 10px 25px rgba(78,136,237,.22) !important; }
button.primary { background: linear-gradient(120deg, #4e88ed, #586fd4) !important; border: 1px solid rgba(255,255,255,.12) !important; }
button.secondary { border: 1px solid var(--forge-border) !important; }
button, input, textarea, select { border-radius: 10px !important; }
input, textarea, select, .input-container, .wrap { border-color: var(--forge-border) !important; }
.tab-nav { border-bottom: 1px solid var(--forge-border) !important; gap: 5px !important; }
.tab-nav button { color: var(--forge-muted) !important; border-radius: 10px 10px 0 0 !important; font-weight: 620 !important; }
.tab-nav button.selected { color: #eef5ff !important; border-color: var(--forge-accent) !important; background: rgba(114,167,255,.08) !important; }
.block { border-color: var(--forge-border) !important; }
.step { background: #25344b; color: #dce8f8; width: 32px; height: 32px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center; font-weight: 700; margin-right: 10px; }
.step-active { background: linear-gradient(135deg, #4e88ed, #55d6c2); }
.success { background: #185e56; color: #c8fff4; border: 1px solid #2b998b; padding: 12px 20px; border-radius: 12px; font-weight: 600; }
.warning { background: #4a381a; color: #ffe4b5; border: 1px solid #8b6728; padding: 12px 20px; border-radius: 12px; }
.model-tag { display:inline-flex; border:1px solid rgba(114,167,255,.25); background:rgba(114,167,255,.08); color:#a9c8ff; border-radius:999px; padding:6px 10px; font-size:11px; font-weight:700; }
.model-specs, .run-specs { display:grid; grid-template-columns:repeat(auto-fit,minmax(145px,1fr)); gap:10px; margin-top:16px; }
.model-specs > div, .run-specs > div { display:flex; flex-direction:column; gap:5px; padding:12px; border:1px solid var(--forge-border); border-radius:11px; background:rgba(255,255,255,.018); min-width:0; }
.model-specs span, .run-specs span { color:var(--forge-muted); font-size:11px; }
.model-specs b, .run-specs b { color:var(--forge-text); font-size:12px; overflow-wrap:anywhere; }
#forge-tabs { margin-top: 10px; }
#forge-tabs .tab-nav {
  position: sticky; top: 8px; z-index: 20; overflow-x: auto; flex-wrap: nowrap !important;
  padding: 7px; border: 1px solid rgba(145,161,184,.16) !important; border-radius: 15px;
  background: rgba(15,24,41,.88); backdrop-filter: blur(14px); box-shadow: 0 12px 32px rgba(0,0,0,.18);
  scrollbar-width: thin;
}
#forge-tabs .tab-nav button {
  flex: 0 0 auto; min-height: 42px; padding: 9px 15px !important; border: 1px solid transparent !important;
  border-radius: 10px !important; color: #9aabc2 !important; white-space: nowrap; transition: .18s ease;
}
#forge-tabs .tab-nav button:hover { background: rgba(114,167,255,.08) !important; color: #e6edf7 !important; }
#forge-tabs .tab-nav button.selected {
  color: #f4f7fc !important; border-color: rgba(114,167,255,.28) !important;
  background: linear-gradient(135deg, rgba(78,136,237,.2), rgba(85,214,194,.09)) !important;
  box-shadow: inset 0 -2px 0 #72a7ff;
}
#forge-tabs > .tabitem { padding: 22px 3px 36px; }
.gradio-container .prose p { color: #b0bfd3; line-height: 1.7; }
.gradio-container button:focus-visible, .gradio-container input:focus-visible,
.gradio-container textarea:focus-visible, .gradio-container select:focus-visible {
  outline: 2px solid #72a7ff !important; outline-offset: 2px;
}
.forge-hero {
  position: relative; overflow: hidden; border: 1px solid rgba(114,167,255,.2); border-radius: 22px;
  padding: clamp(24px, 4vw, 42px); margin-bottom: 20px;
  background: radial-gradient(ellipse at 88% 0%, rgba(85,214,194,.16), transparent 35%),
              linear-gradient(125deg, rgba(25,43,71,.96), rgba(17,26,45,.98) 65%, rgba(25,38,60,.96));
  box-shadow: 0 18px 50px rgba(0,0,0,.2);
}
.forge-hero:after { content: ""; position: absolute; width: 230px; height: 230px; right: -95px; bottom: -145px; border: 1px solid rgba(114,167,255,.12); border-radius: 50%; box-shadow: 0 0 0 24px rgba(114,167,255,.025), 0 0 0 50px rgba(114,167,255,.02); pointer-events: none; }
.forge-eyebrow { color: #83b4ff; font-size: 11px; font-weight: 800; letter-spacing: .15em; text-transform: uppercase; }
.forge-hero h2 { margin: 10px 0 8px; color: #f4f7fc; font-size: clamp(25px, 3.5vw, 37px); line-height: 1.12; letter-spacing: -.04em; }
.forge-hero p { max-width: 760px; margin: 0; color: #afc0d5; font-size: 14px; line-height: 1.75; }
.forge-pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 19px; }
.forge-pill { border: 1px solid rgba(145,161,184,.2); border-radius: 999px; padding: 6px 10px; color: #c4d1e2; background: rgba(255,255,255,.035); font-size: 11px; font-weight: 650; }
.forge-path-card {
  min-height: 250px; padding: 22px !important; border: 1px solid rgba(145,161,184,.18) !important;
  border-radius: 18px !important; background: linear-gradient(145deg, rgba(22,35,58,.96), rgba(16,25,42,.97)) !important;
  box-shadow: 0 12px 32px rgba(0,0,0,.14); transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
}
.forge-path-card:hover { transform: translateY(-2px); border-color: rgba(114,167,255,.4) !important; box-shadow: 0 18px 38px rgba(0,0,0,.22); }
.forge-path-card-primary { border-color: rgba(114,167,255,.32) !important; background: linear-gradient(145deg, rgba(32,54,87,.97), rgba(18,31,52,.98)) !important; }
.forge-path-card-scratch { background: linear-gradient(145deg, rgba(23,49,56,.88), rgba(16,27,42,.98)) !important; }
.forge-path-card .prose { margin: 0 !important; }
.forge-path-card h3 { margin: 9px 0 8px !important; font-size: 20px !important; }
.forge-path-card p { color: #a9bad1 !important; font-size: 13px; line-height: 1.7; }
.forge-path-card button { width: 100%; min-height: 46px; margin-top: 15px; }
.forge-path-label { color: #7eb2ff; font-size: 10px; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }
.forge-path-card-scratch .forge-path-label { color: #76dece; }
.workflow-step-card { display: flex; gap: 12px; align-items: flex-start; min-height: 106px; padding: 15px; border: 1px solid rgba(145,161,184,.14); border-radius: 14px; background: rgba(17,26,45,.72); }
.workflow-step-number { flex: 0 0 28px; height: 28px; display: grid; place-items: center; border: 1px solid rgba(114,167,255,.3); border-radius: 9px; background: rgba(114,167,255,.1); color: #a9c8ff; font-size: 11px; font-weight: 800; }
.workflow-step-card strong { display: block; margin: 1px 0 5px; color: #e6edf7; font-size: 12px; }
.workflow-step-card span { display: block; color: #91a1b8; font-size: 11px; line-height: 1.55; }
.forge-side-panel { height: 100%; padding: 22px !important; border: 1px solid rgba(85,214,194,.18) !important; border-radius: 18px !important; background: linear-gradient(155deg, rgba(22,45,53,.75), rgba(17,26,45,.98)) !important; }
.forge-side-panel .prose { margin: 0 !important; }
.forge-continue-row { display: flex; gap: 10px; justify-content: flex-end; margin: 16px 0 4px; }
.dataset-quality { margin-top: 14px; padding: 18px; border: 1px solid rgba(114,167,255,.18); border-radius: 16px; background: linear-gradient(145deg, rgba(22,35,58,.92), rgba(16,25,42,.96)); }
.dataset-quality.warning { border-color: rgba(240,182,93,.28); }
.quality-heading { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; }
.quality-heading h3 { margin: 5px 0 0; font-size: 17px; }
.quality-field { max-width: 100%; padding: 6px 10px; border: 1px solid rgba(114,167,255,.2); border-radius: 999px; color: #b8cbe5; background: rgba(114,167,255,.07); font-size: 11px; overflow-wrap: anywhere; }
.quality-grid { display: grid; grid-template-columns: repeat(auto-fit,minmax(130px,1fr)); gap: 9px; margin-top: 15px; }
.quality-metric { display: flex; flex-direction: column; gap: 6px; min-height: 60px; padding: 11px; border: 1px solid rgba(145,161,184,.14); border-radius: 11px; background: rgba(255,255,255,.02); }
.quality-metric span { color: #91a1b8; font-size: 10px; text-transform: uppercase; letter-spacing: .06em; }
.quality-metric b { color: #e6edf7; font-size: 13px; overflow-wrap: anywhere; }
.quality-warnings { margin: 12px 0 0; padding: 10px 14px 10px 30px; border-radius: 10px; background: rgba(240,182,93,.07); color: #f5d59d; font-size: 12px; line-height: 1.6; }
.quality-ok { margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: rgba(85,214,194,.08); color: #a6ede2; font-size: 12px; }
.quality-footnote { margin-top: 11px; color: #8293aa; font-size: 10px; line-height: 1.55; }
@media (max-width: 760px) {
  .gradio-container { padding: 12px !important; }
  .header { padding: 22px; border-radius: 16px; }
  .header-badge { white-space: normal; }
  #forge-tabs .tab-nav { top: 3px; }
  #forge-tabs .tab-nav button { padding: 8px 12px !important; min-height: 38px; }
  #forge-tabs > .tabitem { padding: 16px 0 28px; }
  .forge-path-card { min-height: 0; }
  .workflow-step-card { min-height: 0; }
}
"""

# Curated model IDs are suggestions; access, license, and hardware requirements vary.
MODELS = [
    "Qwen2 0.5B Instruct — compact default",
    "SmolLM2 360M — smallest option",
    "TinyLlama 1.1B Chat",
    "Phi-2 2.7B",
    "Gemma 2B",
    "Llama 3.2 1B — gated access may apply",
    "Mistral 7B — larger GPU recommended",
    "Custom model ID or local folder",
]
MODEL_MAP = {
    "Qwen2 0.5B Instruct — compact default": "Qwen/Qwen2-0.5B-Instruct",
    "SmolLM2 360M — smallest option": "HuggingFaceTB/SmolLM2-360M",
    "TinyLlama 1.1B Chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "Phi-2 2.7B": "microsoft/phi-2",
    "Gemma 2B": "google/gemma-2b",
    "Llama 3.2 1B — gated access may apply": "meta-llama/Llama-3.2-1B",
    "Mistral 7B — larger GPU recommended": "mistralai/Mistral-7B-v0.1",
    "Custom model ID or local folder": "custom",
}
def clean_id(choice): return MODEL_MAP.get(choice, choice)

def is_colab():
    """Return whether this process is running inside a Google Colab runtime."""
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return False
    return True


def _public_share_enabled():
    """Require an explicit environment opt-in before creating a public Gradio link."""
    return os.environ.get("GRADIO_SHARE", "").strip().lower() in {"1", "true", "yes", "on"}

def model_id_from_choice(choice, custom_id=""):
    """Resolve the selected catalog item or a user-entered Hugging Face ID."""
    model_id = clean_id(choice)
    return str(custom_id or "").strip() if model_id == "custom" else str(model_id or "").strip()


STARTER_TRAINING_SETTINGS = {
    "training_method": "LoRA adapters",
    "epochs": 1,
    "batch_size": 1,
    "learning_rate": "2e-4",
    "grad_accum": 4,
    "lora_rank": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "use_dora": False,
    "use_neftune": False,
    "use_packing": False,
    "use_rs_lora": False,
    "use_flash": False,
    "use_checkpointing": True,
    "precision": "auto",
    "optimizer": "auto",
    "max_seq_len": 512,
    "early_stopping": False,
    "early_stopping_patience": 2,
}


def starter_training_config(model_choice, custom_id=""):
    """Return a beginner-friendly run preset, or None for an incomplete custom model."""
    model_choice = model_choice if model_choice in MODELS else MODELS[0]
    model_id = model_id_from_choice(model_choice, custom_id)
    if not model_id:
        return None
    custom_model_id = str(custom_id or "").strip() if clean_id(model_choice) == "custom" else ""
    return {
        "model_choice": model_choice,
        "custom_model_id": custom_model_id,
        "model_id": model_id,
        **STARTER_TRAINING_SETTINGS,
    }


def gpu_html():
    info = get_gpu_info()
    has_torch = info.get("torch_version", "Not installed") != "Not installed"
    has_gpu = bool(info.get("has_gpu"))
    color = "#55d6c2" if has_gpu else ("#72a7ff" if has_torch else "#f0b65d")
    status = "CUDA ready" if has_gpu else ("CPU runtime" if has_torch else "Training runtime missing")
    torch_label = info.get("torch_version", "Not installed")
    return f"""
    <div class="card compute-card" style="padding: 14px 18px !important;">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;">
            <div>
                <div style="font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#91a1b8;font-weight:700;">Compute environment</div>
                <div style="font-weight:700;color:#e6edf7;margin-top:4px;">{escape(str(info.get('available', 'Unknown')))}</div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;border:1px solid {color}55;background:{color}12;border-radius:999px;padding:7px 11px;color:{color};font-size:12px;font-weight:700;">
                <span style="width:7px;height:7px;border-radius:50%;background:{color};display:inline-block;"></span>{status}
            </div>
            <div style="font-size:12px;color:#91a1b8;">Device: {escape(str(info.get('gpu_name', 'CPU')))} &nbsp;·&nbsp; PyTorch {escape(str(torch_label))[:18]}</div>
        </div>
    </div>
    """


def model_html(choice, custom_id, task):
    model_id = model_id_from_choice(choice, custom_id)
    if not model_id:
        return "<div class='card warning'>Enter a model ID or local model folder to continue.</div>"
    info = get_model_info(model_id)
    params = escape(str(info.get("params", "Custom model; check the model card")))
    size = escape(str(info.get("size", "Not listed")))
    vram = escape(str(info.get("vram", "Varies by model and training method")))
    context = escape(str(info.get("context", "Not listed")))
    task_label = escape(str(task or "Causal language modeling"))
    model_label = escape(model_id)
    if os.path.isdir(model_id):
        recommendation = "<span class='model-tag'>Local model directory</span>"
    elif model_id in MODEL_DB:
        recommendation = "<span class='model-tag'>Catalog model</span>"
    else:
        recommendation = "<span class='model-tag'>Model ID or local path</span>"
    return f"""
    <div class='card model-card'>
        <div style='display:flex;align-items:flex-start;justify-content:space-between;gap:14px;flex-wrap:wrap;'>
            <div>
                <div style='font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#91a1b8;font-weight:700;'>Selected base model</div>
                <div style='font-size:19px;font-weight:750;color:#f4f7fc;margin-top:6px;overflow-wrap:anywhere;'>{model_label}</div>
            </div>
            {recommendation}
        </div>
        <div class='model-specs'>
            <div><span>Parameters</span><b>{params}</b></div>
            <div><span>Download size</span><b>{size}</b></div>
            <div><span>Catalog memory estimate</span><b>{vram}</b></div>
            <div><span>Catalog context value</span><b>{context}</b></div>
            <div><span>Training task</span><b>{task_label}</b></div>
        </div>
        <div style='font-size:12px;color:#91a1b8;margin-top:14px;line-height:1.6;'>Model access, license, supported architecture, and memory requirements depend on the model card. Gated models may require Hugging Face authentication.</div>
    </div>
    """


def dataset_quality_html(dataframe, split_ratio):
    """Render a transparent profile of the bounded dataset preview."""
    report = analyze_dataset_preview(dataframe, split_ratio)
    metrics = [
        ("Preview examples", report["preview_rows"]),
        ("Usable text", report["usable_examples"]),
        ("Blank / unusable", report["blank_or_unusable"]),
        ("Duplicates", report["duplicate_examples"]),
        ("Median length", f"{report['median_words']} words"),
        ("Preview split", f"{report['train_preview']} train · {report['validation_preview']} validation"),
    ]
    metric_html = "".join(
        f"<div class='quality-metric'><span>{escape(str(label))}</span><b>{escape(str(value))}</b></div>"
        for label, value in metrics
    )
    warnings = report["warnings"]
    if warnings:
        warning_html = "".join(f"<li>{escape(str(warning))}</li>" for warning in warnings)
        notice = f"<ul class='quality-warnings'>{warning_html}</ul>"
        tone = "warning"
    else:
        notice = "<div class='quality-ok'>Preview checks found no obvious empty or duplicate examples.</div>"
        tone = "ready"
    return f"""
    <section class='dataset-quality {tone}'>
      <div class='quality-heading'>
        <div><div class='forge-eyebrow'>Data readiness · preview check</div>
          <h3>Dataset quality snapshot</h3></div>
        <span class='quality-field'>Text mapping: {escape(str(report['field_mapping']))}</span>
      </div>
      <div class='quality-grid'>{metric_html}</div>
      {notice}
      <div class='quality-footnote'>Analysis covers up to the first 100 preview rows. Length is a whitespace-based estimate, not tokenizer output; inspect the full source before training.</div>
    </section>
    """


def load_data(file, hf_name, split, local_only=True):
    if local_only and file is None and str(hf_name or "").strip():
        message = "Strict local-only mode is on. Upload a local dataset file or turn local-only mode off to access the Hub."
        return None, message, "", dataset_quality_html(None, split), None
    if file is None and not str(hf_name or "").strip():
        message = (
            "Upload a local dataset file."
            if local_only
            else "Add a local dataset file or enter a Hugging Face dataset ID."
        )
        return None, message, "", dataset_quality_html(None, split), None

    file_path = str(getattr(file, "name", file)) if file else None
    dataset_id = (str(hf_name or "").strip() or None) if file_path is None else None
    preview, message = load_dataset_auto(file_path, dataset_id, split, local_only=bool(local_only))
    if preview is None:
        return None, f"Could not load dataset: {message}", "", dataset_quality_html(None, split), None

    source = file_path or dataset_id
    if file_path:
        escaped_path = repr(file_path)
        extension = os.path.splitext(file_path)[1].lower()
        if extension == ".csv":
            code = f"import pandas as pd\ndataset = pd.read_csv({escaped_path})\nprint(dataset.head())"
        elif extension == ".txt":
            code = f"from pathlib import Path\ndataset = Path({escaped_path}).read_text(encoding='utf-8').splitlines()\nprint(dataset[:5])"
        else:
            code = f"import json\nfrom pathlib import Path\ndataset = json.loads(Path({escaped_path}).read_text(encoding='utf-8'))\nprint(dataset[:5] if isinstance(dataset, list) else dataset)"
    else:
        code = (
            "from datasets import load_dataset\n"
            f"dataset = load_dataset({dataset_id!r}, split='train')\n"
            "print(dataset[0])"
        )
    quality = dataset_quality_html(preview, split)
    return preview.head(20), f"{message}\nTraining will use a {float(split):.0%} validation split when the dataset has enough examples.", code, quality, source


def load_sample_data():
    """Load the repository's small example dataset for preview and smoke tests."""
    sample_path = "sample_data.csv"
    if not os.path.isfile(sample_path):
        return None, "Sample dataset file was not found.", "", dataset_quality_html(None, 0.1), None
    preview, message = load_dataset_auto(sample_path, None, 0.1)
    if preview is None:
        return None, message, "", dataset_quality_html(None, 0.1), None
    quality = dataset_quality_html(preview, 0.1)
    return preview.head(20), f"{message} This small sample is for workflow checks; use a suitable dataset for meaningful fine-tuning.", "import pandas as pd\ndataset = pd.read_csv('sample_data.csv')\nprint(dataset.head())", quality, sample_path


def parse_lr(val):
    """Parse a learning-rate choice and fall back safely for invalid input."""
    candidate = str(val or "").split(" - ", 1)[0].strip().split()
    try:
        learning_rate = float(candidate[0])
    except (IndexError, ValueError, TypeError):
        return 2e-4
    return learning_rate if 0 < learning_rate < float("inf") else 2e-4

def training_flow(
    model_choice,
    custom_id,
    task,
    dataset_source,
    validation_split,
    epochs,
    batch_size,
    grad_accum,
    learning_rate,
    training_method,
    lora_rank,
    lora_alpha,
    lora_dropout,
    use_dora,
    use_neftune,
    use_packing,
    use_rs_lora,
    use_flash,
    use_checkpointing,
    precision,
    optimizer,
    max_seq_len,
    early_stopping=False,
    early_stopping_patience=2,
    deduplicate_data=False,
    local_only=True,
):
    """Run the selected real fine-tuning mode and stream observed run metrics."""
    model_id = model_id_from_choice(model_choice, custom_id)
    if not model_id:
        message = "Select a catalog model or enter a model ID/local model folder before starting."
        yield message, None, "Configuration required", gpu_html(), "", "<div class='card'>No run started.</div>", "", "", gr.update()
        return
    if not dataset_source:
        message = "Load a local dataset before starting, or disable local-only mode to use a Hub dataset."
        yield message, None, "Dataset required", gpu_html(), "", "<div class='card'>No run started.</div>", "", "", gr.update()
        return
    if local_only and not os.path.isfile(str(dataset_source)):
        message = "Strict local-only mode needs a local dataset file. Upload or select a local CSV, JSONL, JSON, or TXT file."
        yield message, None, "Local dataset required", gpu_html(), "", "<div class='warning'>No run started; remote datasets are disabled.</div>", "", "", gr.update()
        return

    method = str(training_method or "LoRA adapters")
    use_lora = method != "Full fine-tuning"
    use_qlora = method == "QLoRA 4-bit"
    try:
        lr_value = parse_lr(learning_rate)
        validation_split = float(validation_split or 0.0)
        config = {
            "model_id": model_id,
            "task": task,
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "grad_accum": int(grad_accum),
            "lr": lr_value,
            "lora_r": int(lora_rank),
            "lora_alpha": int(lora_alpha),
            "lora_dropout": float(lora_dropout),
            "use_lora": use_lora,
            "use_qlora": use_qlora,
            "dora": bool(use_dora),
            "neftune": bool(use_neftune),
            "packing": bool(use_packing),
            "rs_lora": bool(use_rs_lora),
            "use_flash": bool(use_flash),
            "gradient_checkpointing": bool(use_checkpointing),
            "precision": str(precision or "auto").lower(),
            "optimizer": str(optimizer or "auto").lower(),
            "max_seq_len": int(max_seq_len),
            "validation_split": validation_split,
            "early_stopping": bool(early_stopping),
            "early_stopping_patience": max(1, int(early_stopping_patience)),
            "deduplicate": bool(deduplicate_data),
            "local_only": bool(local_only),
            "dataset_path": dataset_source,
        }
    except (TypeError, ValueError) as exc:
        message = f"Invalid training configuration: {exc}"
        yield message, None, "Invalid configuration", gpu_html(), "", f"<div class='warning'>{escape(message)}</div>", "", "", gr.update()
        return

    method_label = "QLoRA 4-bit" if use_qlora else ("LoRA adapters" if use_lora else "Full fine-tuning")
    dataset_label = os.path.basename(dataset_source) if os.path.isfile(str(dataset_source)) else str(dataset_source)
    checkpoint_selection = "Best validation loss" if validation_split > 0 else "Last epoch (no validation)"
    if early_stopping and validation_split > 0:
        early_stopping_label = f"On · patience {max(1, int(early_stopping_patience))}"
    elif early_stopping:
        early_stopping_label = "Requested · needs validation"
    else:
        early_stopping_label = "Off"
    deduplicate_label = "On · normalized exact duplicates" if deduplicate_data else "Off"
    config_card = f"""
    <div class='card'>
      <div style='font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#91a1b8;font-weight:700;'>Run configuration</div>
      <div class='run-specs'>
        <div><span>Method</span><b>{escape(method_label)}</b></div>
        <div><span>Base model</span><b>{escape(model_id)}</b></div>
        <div><span>Dataset</span><b>{escape(dataset_label)}</b></div>
        <div><span>Access mode</span><b>{'Local-only' if local_only else 'Online access allowed'}</b></div>
        <div><span>Epochs · batch</span><b>{int(epochs)} · {int(batch_size)}</b></div>
        <div><span>Sequence length</span><b>{int(max_seq_len)} tokens</b></div>
        <div><span>Validation split</span><b>{validation_split:.0%}</b></div>
        <div><span>Early stopping</span><b>{escape(early_stopping_label)}</b></div>
        <div><span>Duplicate removal</span><b>{escape(deduplicate_label)}</b></div>
        <div><span>Checkpoint policy</span><b>{escape(checkpoint_selection)}</b></div>
      </div>
    </div>
    """
    code = get_training_code(config)
    logs = [
        f"Starting {method_label} run for {model_id}.",
        f"Dataset source: {dataset_label}",
        f"Access mode: {'strict local-only' if local_only else 'Hub access allowed'}.",
        f"Epochs: {int(epochs)} | Batch size: {int(batch_size)} | Learning rate: {lr_value:g}",
    ]
    train_points = []
    eval_points = []
    checkpoint_path = None
    last_status = "Preparing model and dataset…"
    last_results = "<div class='card'>Waiting for the training runtime to report metrics.</div>"

    for update in train_model(config, dataset_source):
        if update.get("log"):
            logs.append(update["log"])
        if update.get("error"):
            message = str(update["error"])
            error_card = f"<div class='card'><b>Training failed</b><div style='margin-top:8px;color:#f2b8b5'>{escape(message)}</div></div>"
            yield "\n".join(logs[-100:]), None, "Training failed", gpu_html(), config_card, error_card, code, error_card, gr.update()
            return

        metrics = update.get("metrics") or {}
        if not metrics:
            yield "\n".join(logs[-100:]), None, last_status, gpu_html(), config_card, last_results, code, "<div class='card'>Preparing the model and tokenizing the dataset.</div>", gr.update()
            continue

        step = int(metrics.get("step") or 0)
        total_steps = int(metrics.get("total_steps") or 0)
        train_loss = metrics.get("train_loss")
        val_loss = metrics.get("val_loss")
        if train_loss is not None:
            train_points.append({"step": step, "loss": float(train_loss), "series": "Train"})
        if val_loss is not None:
            eval_points.append({"step": step, "loss": float(val_loss), "series": "Validation"})
        plot_df = pd.DataFrame(train_points + eval_points, columns=["step", "loss", "series"])

        loss_summary = f"Train loss {float(train_loss):.4f}" if train_loss is not None else "Evaluation update"
        if val_loss is not None:
            loss_summary += f" · Validation loss {float(val_loss):.4f}"
        last_status = (
            f"Step {step}/{total_steps or '—'} · {loss_summary} · "
            f"Elapsed {metrics.get('elapsed', '—')} · ETA {metrics.get('eta', '—')}"
        )
        runtime = f"""
        <div class='card'>
          <div style='font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:#91a1b8;font-weight:700;'>Observed run metrics</div>
          <div class='run-specs'>
            <div><span>Training step</span><b>{step} / {total_steps or '—'}</b></div>
            <div><span>Training loss</span><b>{escape(str(train_loss if train_loss is not None else '—'))}</b></div>
            <div><span>Validation loss</span><b>{escape(str(val_loss if val_loss is not None else 'Not measured yet'))}</b></div>
            <div><span>Step rate</span><b>{escape(str(metrics.get('steps_per_sec', '—')))} steps/sec</b></div>
            <div><span>Elapsed</span><b>{escape(str(metrics.get('elapsed', '—')))}</b></div>
            <div><span>Device memory</span><b>{escape(str(metrics.get('gpu_mem', '—')))}</b></div>
          </div>
          <div style='font-size:11px;color:#91a1b8;margin-top:12px;'>Loss is a training diagnostic, not a standalone measure of model quality.</div>
        </div>
        """
        last_results = runtime
        checkpoint_path = update.get("save_dir", checkpoint_path)
        final_state = checkpoint_path if update.get("finished") else gr.update()
        yield (
            "\n".join(logs[-100:]),
            plot_df,
            last_status,
            gpu_html(),
            config_card,
            last_results,
            code,
            runtime,
            final_state,
        )
        if update.get("finished"):
            summary = update.get("results") or {}
            final_loss = summary.get("final_loss")
            best_val = summary.get("best_val_loss")
            final_metrics = [
                f"<div><span>Final training loss</span><b>{escape(str(final_loss if final_loss is not None else 'Not recorded'))}</b></div>",
                f"<div><span>Best validation loss</span><b>{escape(str(best_val if best_val is not None else 'Not measured'))}</b></div>",
                f"<div><span>Training steps</span><b>{escape(str(summary.get('total_steps', '—')))}</b></div>",
                f"<div><span>Validation check</span><b>{escape(str(summary.get('overfitting', 'Not measured')))}</b></div>",
            ]
            model_summary = f"""
            <div class='card-green'>
              <div style='font-size:16px;font-weight:750;color:#c8fff4;'>Training run completed</div>
              <div class='run-specs'>{''.join(final_metrics)}</div>
              <div style='font-size:12px;color:#91a1b8;margin-top:12px;'>Checkpoint saved to <code>{escape(str(checkpoint_path or 'unknown'))}</code>. Evaluate representative prompts before relying on this model.</div>
            </div>
            """
            last_status = f"Completed · {method_label} · {model_id}"
            yield (
                "\n".join(logs[-100:]),
                plot_df,
                last_status,
                gpu_html(),
                config_card,
                model_summary,
                code,
                model_summary,
                checkpoint_path or gr.update(),
            )
            return

def load_results():
    """Load the latest completed training run and display observed metrics only."""
    results_path = "./checkpoints/results.json"
    history_path = "./checkpoints/training_history.json"
    info_path = "./checkpoints/final_info.json"
    if not os.path.isfile(info_path):
        empty = "<div class='card'>No completed training run is available yet.</div>"
        return empty, pd.DataFrame(columns=["step", "loss", "series"]), "No run", "No history"

    try:
        with open(info_path, encoding="utf-8") as file:
            info = json.load(file)
        if os.path.isfile(results_path):
            with open(results_path, encoding="utf-8") as file:
                results = json.load(file)
        else:
            results = {}
        if os.path.isfile(history_path):
            with open(history_path, encoding="utf-8") as file:
                history = json.load(file)
        else:
            history = []

        model_id = escape(str(info.get("model_id", "Unknown")))
        method = escape(str(info.get("model_mode", "Unknown")))
        checkpoint = escape(str(info.get("checkpoint_path", "Unknown")))
        summary = results or info.get("results", {}) or {}
        values = [
            ("Model", model_id),
            ("Method", method),
            ("Final train loss", summary.get("final_loss", "Not recorded")),
            ("Best validation loss", summary.get("best_val_loss") if summary.get("best_val_loss") is not None else "Not measured"),
            ("Observed steps", summary.get("total_steps", "Not recorded")),
            ("Validation", summary.get("overfitting", "Not measured")),
            ("Checkpoint", checkpoint),
        ]
        metrics_html = "".join(
            f"<div><span>{escape(str(label))}</span><b>{escape(str(value))}</b></div>"
            for label, value in values
        )
        html = f"""
        <div class='card-green'>
          <div style='font-size:18px;font-weight:750;color:#c8fff4;'>Latest completed training run</div>
          <div class='run-specs'>{metrics_html}</div>
          <div style='font-size:12px;color:#91a1b8;margin-top:12px;'>Loss is a training diagnostic, not a quality score. Test on held-out examples and review the model's license and intended use before deployment.</div>
        </div>
        """
        plot_data = []
        for entry in history:
            if entry.get("train_loss") is not None:
                plot_data.append({"step": entry.get("step", 0), "loss": entry["train_loss"], "series": "Train"})
            if entry.get("val_loss") is not None:
                plot_data.append({"step": entry.get("step", 0), "loss": entry["val_loss"], "series": "Validation"})
        plot_df = pd.DataFrame(plot_data, columns=["step", "loss", "series"])
        history_text = json.dumps(history[:10], indent=2)
        if len(history) > 10:
            history_text += f"\n... {len(history) - 10} additional log entries"
        return html, plot_df, json.dumps(results or info, indent=2), history_text
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        error = escape(str(exc))
        return f"<div class='card'>Could not read the latest run: {error}</div>", pd.DataFrame(columns=["step", "loss", "series"]), "Run data unavailable", "Run data unavailable"

# === LLM Forge Studio UI ===
with gr.Blocks(
    title="LLM Forge Studio | Model Lab",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="teal", neutral_hue="slate"),
    css=CSS,
    analytics_enabled=False,
) as app:
    dataset_path = gr.State(None)
    trained_checkpoint_path = gr.State(None)

    gr.HTML("""
    <div class="header">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:22px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:16px;min-width:250px;">
          <div style="width:48px;height:48px;border-radius:15px;display:grid;place-items:center;background:linear-gradient(145deg,#72a7ff,#55d6c2);color:#07101c;font-size:17px;font-weight:850;letter-spacing:-.06em;">LF</div>
          <div>
            <h1>LLM Forge Studio</h1>
            <p>Build, fine-tune, evaluate, and package open-weight language models.</p>
          </div>
        </div>
        <div class="header-badge"><span style="color:#55d6c2;">●</span> Local-first model workflow &nbsp;·&nbsp; Python + Gradio</div>
      </div>
    </div>
    """)

    with gr.Row(equal_height=True):
        with gr.Column(scale=5):
            gpu_status = gr.HTML(gpu_html())
        with gr.Column(scale=3, min_width=230):
            local_only_mode = gr.Checkbox(
                value=True,
                label="Strict local-only mode",
                info="Checked: blocks Hub datasets, model downloads/uploads, and automatic tool clones. Prompts/data are processed on the app host; Colab itself runs remotely.",
            )
        with gr.Column(scale=1, min_width=110):
            refresh_gpu = gr.Button("Refresh compute", size="sm")

    with gr.Tabs(selected="overview", elem_id="forge-tabs") as workflow_tabs:
        with gr.Tab("Overview", id="overview"):
            gr.HTML("""
            <section class="forge-hero">
              <div class="forge-eyebrow">LLM Forge · Model development workspace</div>
              <h2>From your first dataset to a model you can test.</h2>
              <p>Choose the path that fits your goal: adapt an existing open-weight model with your examples, or experiment with a small language model initialized from scratch. Keep each step visible, reproducible, and easy to review.</p>
              <div class="forge-pill-row">
                <span class="forge-pill">Fine-tuning · LoRA / QLoRA</span>
                <span class="forge-pill">Small from-scratch experiments</span>
                <span class="forge-pill">Local-first Gradio workflow</span>
              </div>
            </section>
            """)
            gr.Markdown("### Choose a starting path")
            gr.Markdown("You can switch paths later. Both workflows share the dataset loader and report when a real model runtime is unavailable.")
            with gr.Row(equal_height=True):
                with gr.Column(scale=1, elem_classes=["forge-path-card", "forge-path-card-primary"]):
                    gr.HTML("<div class='forge-path-label'>01 · ADAPT AN EXISTING MODEL</div>")
                    gr.Markdown("### Fine-tune a model")
                    gr.Markdown("Start from a supported Hugging Face causal language model. Load your examples, choose LoRA, QLoRA, or full fine-tuning, then review the recorded run and test the checkpoint.")
                    start_finetune_btn = gr.Button("Set up fine-tuning →", variant="primary", size="lg")
                with gr.Column(scale=1, elem_classes=["forge-path-card", "forge-path-card-scratch"]):
                    gr.HTML("<div class='forge-path-label'>02 · EXPERIMENT FROM ZERO</div>")
                    gr.Markdown("### Create a small model from scratch")
                    gr.Markdown("Initialize a compact GPT-style model and tokenizer from your text. This is an educational/research experiment—not a replacement for a pretrained foundation model.")
                    start_scratch_btn = gr.Button("Open scratch workspace →", variant="secondary", size="lg")

            with gr.Row(equal_height=True):
                with gr.Column(scale=3):
                    gr.Markdown("### A clear, repeatable workflow")
                    gr.HTML("""
                    <div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin:10px 0 8px;'>
                      <div class='workflow-step-card'><div class='workflow-step-number'>01</div><div><strong>Choose a model</strong><span>Check its license, access, architecture, and hardware needs.</span></div></div>
                      <div class='workflow-step-card'><div class='workflow-step-number'>02</div><div><strong>Prepare your data</strong><span>Preview local files; Hub datasets require online mode.</span></div></div>
                      <div class='workflow-step-card'><div class='workflow-step-number'>03</div><div><strong>Run &amp; review</strong><span>Track Trainer metrics and keep an eye on the run log.</span></div></div>
                      <div class='workflow-step-card'><div class='workflow-step-number'>04</div><div><strong>Evaluate &amp; export</strong><span>Test held-out prompts before packaging a checkpoint.</span></div></div>
                    </div>
                    """)
                with gr.Column(scale=2, elem_classes=["forge-side-panel"]):
                    gr.HTML("<div class='forge-eyebrow'>Before your first run</div>")
                    gr.Markdown("### A few useful checks")
                    gr.Markdown("""• Review the model and dataset licenses.
• Keep a separate copy of your source data.
• Use held-out examples to check task quality.
• Confirm the compute status above; hardware estimates are not a fit guarantee.""")
                    open_dataset_btn = gr.Button("Open dataset workspace →", variant="secondary")
                    with gr.Accordion("Install the optional training runtime", open=False):
                        gr.Markdown("The UI can be explored without PyTorch. Real training and inference need a platform-appropriate PyTorch build plus the optional libraries.")
                        gr.Code(value="make install-cpu  # CPU training\nmake install-gpu  # NVIDIA CUDA training", language="shell", label="Install commands")
                    gr.Markdown("The included sample CSV checks the workflow only; it is not representative training data.")

        with gr.Tab("Base model", id="base-model"):
            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### Select a model to adapt")
                    gr.Markdown("Choose a supported causal language model or enter a model ID/local folder. In strict local-only mode, model weights must already exist in that folder or this machine's Hugging Face cache; the app will not download them. Turn local-only off only if you explicitly want Hub access.")
                    model_dropdown = gr.Dropdown(choices=MODELS, value=MODELS[0], label="Base model")
                    custom_model_id = gr.Textbox(label="Custom model ID or local model folder (used for the custom option)", placeholder="./models/my-model or organization/model-name")
                    task_dropdown = gr.State("Causal language modeling")
                    model_info = gr.HTML(model_html(MODELS[0], "", "Causal language modeling"))
                    with gr.Accordion("Python configuration", open=False):
                        maker_code = gr.Code(language="python", value=generate_maker_code(clean_id(MODELS[0]), "Causal language modeling"), label="Model loading example")
                        generate_maker_code_btn = gr.Button("Refresh model snippet", size="sm")
                with gr.Column(scale=1):
                    gr.Markdown("### Training methods")
                    gr.HTML("""
                    <div class='card'>
                      <div style='font-weight:700;color:#dbeafe;'>LoRA adapters</div>
                      <div style='font-size:12px;color:#91a1b8;margin:5px 0 16px;'>Updates a small adapter while leaving base weights frozen; usually the best starting point.</div>
                      <div style='font-weight:700;color:#dbeafe;'>QLoRA 4-bit</div>
                      <div style='font-size:12px;color:#91a1b8;margin:5px 0 16px;'>Loads quantized base weights for lower memory use. Requires a compatible CUDA GPU and bitsandbytes.</div>
                      <div style='font-weight:700;color:#dbeafe;'>Full fine-tuning</div>
                      <div style='font-size:12px;color:#91a1b8;margin-top:5px;'>Updates all model weights; memory and compute requirements are substantially higher.</div>
                    </div>
                    <div class='warning' style='margin-top:12px;font-size:12px;'>The runtime shown above reports available hardware. It does not guarantee that every model fits; estimate memory using the model card and your sequence length.</div>
                    """)
                    continue_to_dataset_btn = gr.Button("Continue to dataset →", variant="primary")

        # From-scratch language-model experiment
        with gr.Tab("From scratch", id="from-scratch"):
            gr.Markdown("### Initialize and pre-train a small language model")
            gr.Markdown("This experimental path builds a randomly initialized GPT-2-style model and tokenizer from your corpus. It is intended for learning and narrow-domain experiments; it does not provide the broad capabilities of a production foundation model.")
            with gr.Row():
                gr.Markdown("**First step:** choose a local corpus in the Dataset workspace. The same selected file is available to both training paths.")
                scratch_open_dataset_btn = gr.Button("Choose dataset →", variant="secondary", scale=0)
            with gr.Row():
                with gr.Column(scale=1):
                    scratch_model_name = gr.Textbox(label="Output model name", value="my-first-model", placeholder="e.g. urdu-domain-model")
                    scratch_arch = gr.Dropdown(
                        choices=[
                            "tiny-10M - ~10M parameters",
                            "small-50M - ~50M parameters",
                            "base-124M - ~124M parameters",
                            "medium-350M - ~350M parameters",
                            "custom - set dimensions below",
                        ],
                        value="tiny-10M - ~10M parameters",
                        label="Architecture preset",
                    )
                    scratch_arch_info = gr.HTML("<div class='card'><b>tiny-10M · ~10M parameters</b><div class='run-specs'><div><span>Layers</span><b>4</b></div><div><span>Hidden size</span><b>256</b></div><div><span>Heads</span><b>4</b></div><div><span>Vocab preset</span><b>10,000</b></div></div><div style='font-size:12px;color:#91a1b8;margin-top:10px;'>Small experimental model. A newly initialized model will not have the capabilities of a pretrained foundation model.</div></div>")
                    with gr.Accordion("Architecture and tokenizer", open=False):
                        scratch_layers = gr.Slider(2, 32, value=4, step=1, label="Transformer layers")
                        scratch_hidden = gr.Slider(128, 2048, value=256, step=64, label="Hidden size")
                        scratch_heads = gr.Slider(2, 32, value=4, step=1, label="Attention heads")
                        scratch_inter = gr.Slider(512, 8192, value=1024, step=128, label="Feed-forward size")
                        scratch_vocab = gr.Slider(1000, 50000, value=10000, step=1000, label="Tokenizer vocabulary size")
                        scratch_context = gr.Slider(128, 4096, value=1024, step=128, label="Context length")
                        scratch_tok_type = gr.Dropdown(
                            choices=["BPE", "WordLevel", "Char", "ByteLevel"],
                            value="BPE",
                            label="Tokenizer algorithm",
                        )
                        scratch_train_tok = gr.Checkbox(value=True, label="Train tokenizer from this corpus")
                    with gr.Accordion("Training parameters", open=True):
                        scratch_epochs = gr.Slider(1, 10, value=1, step=1, label="Epochs")
                        scratch_batch = gr.Slider(1, 16, value=1, step=1, label="Batch size")
                        scratch_lr = gr.Dropdown(
                            choices=["1e-4", "3e-4", "5e-4", "1e-3"],
                            value="3e-4",
                            label="Learning rate",
                        )
                    scratch_train_btn = gr.Button("Start from-scratch run", variant="primary", size="lg")
                with gr.Column(scale=2):
                    scratch_status = gr.Textbox(label="Run status", value="Ready. Load a dataset in the Dataset tab first.")
                    scratch_plot = gr.LinePlot(x="step", y="loss", color="type", title="Observed training loss", height=320)
                    scratch_gpu = gr.HTML(gpu_html())
                    scratch_logs = gr.Textbox(label="Training log", lines=12, autoscroll=True)
            with gr.Accordion("Python training example", open=False):
                scratch_code = gr.Code(language="python", label="From-scratch model script")

        # Dataset ingest and preview
        with gr.Tab("Dataset", id="dataset"):
            gr.Markdown("### Load and inspect training data")
            gr.Markdown("Strict local-only mode is enabled by default: use CSV, JSONL, JSON, or TXT files from this machine. Turning the mode off explicitly enables the optional Hugging Face dataset field. Keep an untouched copy of your source data and review samples for privacy, quality, and licensing before training. The selected source is shared by fine-tuning and the from-scratch workflow.")
            with gr.Row():
                with gr.Column(scale=1):
                    file_upload = gr.File(label="Local dataset", file_types=[".csv", ".jsonl", ".json", ".txt"])
                    gr.Markdown("**Optional online source** (turn strict local-only mode off to enable)")
                    hf_dataset_input = gr.Textbox(
                        label="Hugging Face dataset ID",
                        placeholder="organization/dataset-name",
                        interactive=False,
                    )
                    split_slider = gr.Slider(0.0, 0.5, value=0.1, step=0.05, label="Validation split", info="Held-out examples used for evaluation; set to 0 to disable.")
                    deduplicate_data = gr.Checkbox(value=False, label="Remove duplicate examples before training", info="Drops case/whitespace-normalized duplicates in fine-tuning, tuning, and scratch runs.")
                    with gr.Row():
                        load_data_btn = gr.Button("Load dataset", variant="primary")
                        sample_data_btn = gr.Button("Load sample CSV", variant="secondary")
                    gr.HTML("""
                    <div class='card' style='margin-top:12px;'>
                      <div style='font-weight:700;margin-bottom:8px;'>Accepted dataset fields</div>
                      <div style='font-size:12px;line-height:1.7;color:#91a1b8;'>
                        <div><b>Plain text:</b> a <code>text</code> column or one text line per TXT row.</div>
                        <div><b>Instruction data:</b> <code>instruction</code>, optional <code>input</code>, and <code>output</code>.</div>
                        <div><b>Prompt/completion:</b> <code>prompt</code> with <code>completion</code>, or question/answer columns.</div>
                        <div style='margin-top:8px;'>The small repository sample is for checking the workflow, not for production-quality model training.</div>
                      </div>
                    </div>
                    """)
                with gr.Column(scale=2):
                    data_status = gr.Textbox(label="Dataset status", lines=3, value="No dataset loaded.")
                    data_preview = gr.Dataframe(label="Preview (first 20 rows)", wrap=True, interactive=False)
                    data_quality_report = gr.HTML(dataset_quality_html(None, 0.1))
                    gr.Markdown(
                        "**New to fine-tuning?** Apply the starter setup to fill in LoRA, one epoch, "
                        "batch size 1, and a 512-token limit for your selected model. It only fills "
                        "the form—review it and click Start training when ready. Training still needs "
                        "the optional ML runtime and model weights."
                    )
                    with gr.Row():
                        dataset_to_training_btn = gr.Button("Apply beginner setup →", variant="primary")
                        dataset_advanced_btn = gr.Button("Customize settings →", variant="secondary")
                    dataset_to_scratch_btn = gr.Button("Continue to from scratch →", variant="secondary")
            with gr.Accordion("Dataset loading code", open=False):
                data_code = gr.Code(language="python", label="Python example")

        # Fine-tuning workflow
        with gr.Tab("Train & fine-tune", id="training"):
            gr.Markdown("### Configure a training run")
            gr.Markdown("This tab runs real model training when PyTorch and the selected optional dependencies are installed. Training can take significant time and memory; start with a small sequence length and batch size, then increase only if the device has room.")
            with gr.Row():
                with gr.Column(scale=1):
                    training_method = gr.Radio(
                        choices=["LoRA adapters", "QLoRA 4-bit", "Full fine-tuning"],
                        value="LoRA adapters",
                        label="Training method",
                    )
                    epochs = gr.Slider(1, 10, value=3, step=1, label="Epochs")
                    batch_size = gr.Slider(1, 16, value=1, step=1, label="Per-device batch size")
                    lr = gr.Dropdown(
                        choices=["1e-5", "2e-5", "5e-5", "1e-4", "2e-4", "3e-4"],
                        value="2e-4",
                        label="Learning rate",
                    )
                    with gr.Accordion("Advanced settings", open=False):
                        gr.Markdown("**Adapter configuration**")
                        lora_r = gr.Slider(4, 128, value=16, step=4, label="LoRA rank")
                        lora_alpha = gr.Slider(8, 256, value=32, step=8, label="LoRA alpha")
                        lora_dropout = gr.Slider(0.0, 0.5, value=0.05, step=0.01, label="LoRA dropout")
                        use_dora = gr.Checkbox(value=False, label="Use DoRA adapter")
                        use_rs_lora = gr.Checkbox(value=False, label="Use rank-stabilized LoRA")
                        gr.Markdown("**Sequence and validation**")
                        max_seq_len = gr.Dropdown(choices=[256, 512, 1024, 2048], value=1024, label="Maximum sequence length")
                        grad_accum = gr.Slider(1, 32, value=4, step=1, label="Gradient accumulation steps")
                        use_packing = gr.Checkbox(value=False, label="Pack token sequences", info="When off, batches are grouped by sequence length to reduce padding.")
                        use_early_stopping = gr.Checkbox(value=False, label="Stop early if validation loss stalls")
                        early_stop_patience = gr.Slider(1, 5, value=2, step=1, label="Early-stop patience (evaluation epochs)", info="Only applies with a non-zero validation split.")
                        gr.Markdown("With validation data, the best checkpoint by evaluation loss is restored before the final adapter/model is saved.")
                        gr.Markdown("**Hardware options**")
                        precision = gr.Dropdown(choices=["auto", "fp16", "bf16", "fp32"], value="auto", label="Precision")
                        optimizer = gr.Dropdown(
                            choices=["auto", "adamw_torch", "adamw_8bit", "paged_adamw_8bit"],
                            value="auto",
                            label="Optimizer",
                            info="Auto uses paged 8-bit AdamW for QLoRA and AdamW Torch otherwise.",
                        )
                        use_grad_checkpoint = gr.Checkbox(value=True, label="Gradient checkpointing · lower memory, extra recomputation")
                        use_flash = gr.Checkbox(value=False, label="Flash Attention 2 (requires compatible CUDA setup)")
                        use_neftune = gr.Checkbox(value=False, label="NEFTune embedding noise")
                    train_btn = gr.Button("Start training run", variant="primary", size="lg")
                    run_config_card = gr.HTML("<div class='card'>Run settings will appear here.</div>")
                with gr.Column(scale=2):
                    train_status = gr.Textbox(label="Training status", value="Select a base model and load a dataset to configure a run.")
                    train_plot = gr.LinePlot(x="step", y="loss", color="series", title="Training and validation loss", height=340)
                    with gr.Row():
                        gpu_stats = gr.HTML(gpu_html())
                        training_summary = gr.HTML("<div class='card'>Observed metrics will be shown during training.</div>")
                    train_logs = gr.Textbox(label="Run log", lines=12, autoscroll=True)
                    with gr.Accordion("Run summary", open=True):
                        train_results = gr.HTML("<div class='card'>No completed training run yet.</div>")
            with gr.Row():
                training_to_evaluation_btn = gr.Button("Review run metrics →", variant="secondary")
                training_to_playground_btn = gr.Button("Test a checkpoint →", variant="secondary")
            with gr.Accordion("Reproduce this run in Python", open=False):
                train_code = gr.Code(language="python", label="Generated command-line script")

        # Review measured training signals
        with gr.Tab("Evaluation", id="evaluation"):
            gr.Markdown("### Review the latest training run")
            gr.Markdown("The dashboard reports loss values captured during training. Lower training loss alone does not establish quality; compare outputs on a separate, representative evaluation set before deployment.")
            refresh_results_btn = gr.Button("Refresh run summary", variant="secondary")
            with gr.Row():
                with gr.Column(scale=2):
                    results_display = gr.HTML("<div class='card'>No completed training run is available yet.</div>")
                    results_plot = gr.LinePlot(x="step", y="loss", color="series", title="Observed training history", height=340)
                with gr.Column(scale=1):
                    gr.Markdown("### Evaluation checklist")
                    gr.HTML("""
                    <div class='card'>
                      <div style='font-size:13px;line-height:1.8;color:#b0bfd3;'>
                        <div>• Use examples that were not included in training.</div>
                        <div>• Check factuality, task accuracy, formatting, and safety.</div>
                        <div>• Compare against the original base model.</div>
                        <div>• Review outputs manually before publishing or deploying.</div>
                        <div style='margin-top:10px;color:#91a1b8;font-size:11px;'>Loss and perplexity are not substitutes for task-specific evaluation.</div>
                      </div>
                    </div>
                    """)
            with gr.Accordion("Run metadata", open=False):
                results_json = gr.Code(language="json", label="Latest run record")
                history_json = gr.Code(language="json", label="Training log entries")

        # Interactive testing and batch inference
        with gr.Tab("Playground", id="playground"):
            gr.Markdown("### Test a base model or trained checkpoint")
            gr.Markdown("Select a base, fine-tuned, or from-scratch model and test it with prompts. Inference runs on the machine hosting this app; prompts are not sent to a hosted model service by this workflow. Strict local-only mode uses local/cached weights and reports a cache miss instead of silently downloading or substituting a fake answer. If you run this app on Colab or expose a public link, the host is remote and people with access to that host may see submitted data.")
            with gr.Row():
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(label="Conversation", height=420, type="messages", value=[])
                    chat_input = gr.Textbox(label="Prompt", placeholder="Ask a question or test a task from your evaluation set", lines=2)
                    with gr.Row():
                        chat_btn = gr.Button("Send", variant="primary")
                        clear_chat = gr.Button("Clear conversation", size="sm")
                with gr.Column(scale=1):
                    model_type_test = gr.Dropdown(
                        choices=["Fine-tuned checkpoint", "Base model", "From-scratch model", "Compare base and fine-tuned"],
                        value="Fine-tuned checkpoint",
                        label="Model to test",
                    )
                    temp_slider = gr.Slider(0.0, 2.0, value=0.7, step=0.1, label="Temperature")
                    top_p_slider = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="Top-p")
                    top_k_slider = gr.Slider(1, 100, value=40, step=1, label="Top-k")
                    max_tokens_slider = gr.Slider(10, 512, value=150, step=10, label="Maximum new tokens")
                    rep_penalty = gr.Slider(1.0, 2.0, value=1.1, step=0.1, label="Repetition penalty")
            with gr.Accordion("Batch prompt evaluation", open=False):
                gr.Markdown("Upload a CSV with a prompt, text, input, question, or instruction column. Results show the inference mode. Strict local-only mode returns an unavailable warning instead of substituting a placeholder; demo replies are not model evaluations.")
                batch_file = gr.File(label="Prompt CSV", file_types=[".csv"])
                batch_btn = gr.Button("Run batch", variant="secondary")
                batch_status = gr.Textbox(label="Batch status")
                batch_results = gr.Dataframe(label="Prompt results", wrap=True, interactive=False)
                batch_metrics = gr.Markdown("Run a batch to see timing and mode information.")
            with gr.Accordion("API examples", open=False):
                with gr.Row():
                    api_code = gr.Code(language="python", value=generate_api_code()["python"], label="Python")
                    api_curl = gr.Code(language="shell", value=generate_api_code()["curl"], label="cURL")

        # Package a trained checkpoint
        with gr.Tab("Export", id="export"):
            gr.Markdown("### Package a trained checkpoint")
            gr.Markdown("Export is available after a real model checkpoint has been saved. In strict local-only mode, model loads stay local, Hub publishing is disabled, and GGUF conversion requires a llama.cpp checkout that is already installed. Turn local-only mode off explicitly to allow Hub publishing or an automatic tool clone.")
            with gr.Row():
                with gr.Column(scale=1):
                    export_formats = gr.CheckboxGroup(
                        choices=[
                            ("SafeTensors", "safetensors"),
                            ("PyTorch state dict", "pytorch"),
                            ("GGUF Q4", "gguf_q4"),
                            ("GGUF Q8", "gguf_q8"),
                            ("GGUF F16", "gguf_f16"),
                            ("ONNX (requires Optimum)", "onnx"),
                            ("Ollama Modelfile (requires GGUF)", "ollama"),
                        ],
                        value=["safetensors"],
                        label="Export formats",
                    )
                    gguf_quant = gr.Dropdown(
                        choices=["gguf_q4", "gguf_q8", "gguf_f16"],
                        value="gguf_q4",
                        label="GGUF output type",
                    )
                    push_hub = gr.Checkbox(
                        value=False,
                        label="Upload exported model to Hugging Face Hub",
                        interactive=False,
                        info="Unavailable while strict local-only mode is enabled.",
                    )
                    hub_id = gr.Textbox(label="Hub repository ID", placeholder="username/model-name", visible=False)
                    export_btn = gr.Button("Export checkpoint", variant="primary", size="lg")
                    gr.HTML("""
                    <div class='card' style='margin-top:12px;font-size:12px;line-height:1.7;color:#91a1b8;'>
                      <div style='font-weight:700;color:#e6edf7;margin-bottom:6px;'>Before exporting</div>
                      <div>• Review the base model license and attribution requirements.</div>
                      <div>• For Hub upload, set <code>HF_TOKEN</code> in the server environment and ensure the target repository is permitted.</div>
                      <div>• GGUF and ONNX conversion require their conversion dependencies and disk space.</div>
                    </div>
                    """)
                with gr.Column(scale=2):
                    export_logs = gr.Textbox(label="Export log", lines=10, autoscroll=True)
                    export_results = gr.Dataframe(label="Generated artifacts", wrap=True, interactive=False)
                    with gr.Row():
                        exports_list_btn = gr.Button("Refresh artifact list", size="sm")
                        gguf_download_btn = gr.DownloadButton("Download GGUF", variant="primary", size="sm", visible=False)
                    with gr.Row():
                        modelfile_download_btn = gr.DownloadButton("Download Modelfile", variant="secondary", size="sm", visible=False)
                        safetensors_download_btn = gr.DownloadButton("Download model weights", variant="secondary", size="sm", visible=False)
                    gguf_file_output = gr.File(label="GGUF artifact", visible=False)
            with gr.Accordion("Generated export code", open=False):
                with gr.Row():
                    export_py_code = gr.Code(language="python", label="Python")
                    export_ollama_code = gr.Code(language="shell", label="Ollama / Hub")

        # Optuna hyperparameter search
        with gr.Tab("Hyperparameter search", id="tuning"):
            gr.Markdown("### Search training settings")
            gr.Markdown("Optuna trials run short LoRA jobs against the currently loaded dataset. Results are useful starting points, not guarantees; review them and validate the final model independently. Without the optional ML stack, the app labels placeholder trials as demo-only.")
            with gr.Row():
                with gr.Column(scale=1):
                    tune_lr = gr.Checkbox(value=True, label="Search learning rate")
                    tune_r = gr.Checkbox(value=True, label="Search LoRA rank")
                    tune_bs = gr.Checkbox(value=False, label="Search batch size")
                    tune_epochs = gr.Checkbox(value=False, label="Search epochs")
                    n_trials = gr.Slider(2, 20, value=5, step=1, label="Number of trials")
                    tune_btn = gr.Button("Run search", variant="primary")
                with gr.Column(scale=2):
                    tune_status = gr.Textbox(label="Search status")
                    tune_leaderboard = gr.Dataframe(label="Trial history", interactive=False)
                    best_params = gr.Code(language="json", label="Best trial parameters")
                    tune_logs = gr.Textbox(label="Search log", lines=10, autoscroll=True)
            with gr.Accordion("Generated tuning example", open=False):
                tune_code = gr.Code(language="python", label="Python")

    # Keep the tab navigation usable as a guided workflow, including on narrow screens.
    def select_tab(tab_id):
        def update_selected_tab():
            return gr.update(selected=tab_id)
        return update_selected_tab

    starter_setup_outputs = [
        model_dropdown,
        custom_model_id,
        training_method,
        epochs,
        batch_size,
        lr,
        grad_accum,
        lora_r,
        lora_alpha,
        lora_dropout,
        use_dora,
        use_neftune,
        use_packing,
        use_rs_lora,
        use_flash,
        use_grad_checkpoint,
        precision,
        optimizer,
        max_seq_len,
        use_early_stopping,
        early_stop_patience,
        train_status,
        run_config_card,
        workflow_tabs,
        data_status,
    ]

    def apply_starter_training(model_choice, custom_id, dataset_source, local_only=True):
        """Fill a conservative beginner preset without starting a model download or run."""
        if not dataset_source:
            message = "Load a dataset above first. No training settings were changed."
            return tuple(gr.update() for _ in starter_setup_outputs[:-1]) + (message,)

        config = starter_training_config(model_choice, custom_id)
        if config is None:
            message = "Enter a model ID or local model folder in the Base model tab, or choose a catalog model."
            return tuple(gr.update() for _ in starter_setup_outputs[:-1]) + (message,)

        model_id = escape(config["model_id"])
        if local_only:
            access_note = "Strict local-only mode is on; the model must already be in a local folder or cache."
        else:
            access_note = "Model weights may download when you start the run."
        status = (
            f"Starter settings are ready for {config['model_id']}. Review the run summary and model "
            "requirements, then click Start training when you are ready. " + access_note
        )
        summary = f"""
        <div class='card-green'>
          <div style='font-weight:750;color:#c8fff4;'>Beginner setup applied · no run started</div>
          <div style='margin-top:8px;'>Base model: <b>{model_id}</b></div>
          <div style='margin-top:5px;'>LoRA · 1 epoch · batch size 1 · 512-token limit · gradient checkpointing on</div>
          <div style='margin-top:8px;color:#91a1b8;font-size:12px;'>Review model access, licensing, data rights, and available compute before starting. {escape(access_note)}</div>
        </div>
        """
        return (
            config["model_choice"],
            config["custom_model_id"],
            config["training_method"],
            config["epochs"],
            config["batch_size"],
            config["learning_rate"],
            config["grad_accum"],
            config["lora_rank"],
            config["lora_alpha"],
            config["lora_dropout"],
            config["use_dora"],
            config["use_neftune"],
            config["use_packing"],
            config["use_rs_lora"],
            config["use_flash"],
            config["use_checkpointing"],
            config["precision"],
            config["optimizer"],
            config["max_seq_len"],
            config["early_stopping"],
            config["early_stopping_patience"],
            status,
            summary,
            gr.update(selected="training"),
            gr.update(),
        )

    start_finetune_btn.click(select_tab("base-model"), None, workflow_tabs, queue=False)
    start_scratch_btn.click(select_tab("from-scratch"), None, workflow_tabs, queue=False)
    open_dataset_btn.click(select_tab("dataset"), None, workflow_tabs, queue=False)
    continue_to_dataset_btn.click(select_tab("dataset"), None, workflow_tabs, queue=False)
    scratch_open_dataset_btn.click(select_tab("dataset"), None, workflow_tabs, queue=False)
    dataset_to_training_btn.click(
        apply_starter_training,
        [model_dropdown, custom_model_id, dataset_path, local_only_mode],
        starter_setup_outputs,
    )
    dataset_advanced_btn.click(select_tab("training"), None, workflow_tabs, queue=False)
    dataset_to_scratch_btn.click(select_tab("from-scratch"), None, workflow_tabs, queue=False)
    training_to_evaluation_btn.click(select_tab("evaluation"), None, workflow_tabs, queue=False)
    training_to_playground_btn.click(select_tab("playground"), None, workflow_tabs, queue=False)

    # === EVENTS - Simple and robust ===
    def on_model_change(choice, custom_id, task, local_only=True):
        try:
            model_id = model_id_from_choice(choice, custom_id)
            html = model_html(choice, custom_id, task)
            code = (
                generate_maker_code(model_id, task, local_only=bool(local_only))
                if model_id else "# Enter a model ID or local model folder to generate a loading example."
            )
            api_examples = generate_api_code(
                base_model_id=model_id or "Qwen/Qwen2-0.5B-Instruct",
                local_only=bool(local_only),
            )
            return html, code, api_examples["python"], api_examples["curl"]
        except Exception as exc:
            message = escape(str(exc)[:200])
            api_examples = generate_api_code(local_only=bool(local_only))
            return (
                f"<div class='card'>Could not load model metadata: {message}</div>",
                f"# {message}",
                api_examples["python"],
                api_examples["curl"],
            )

    model_change_inputs = [model_dropdown, custom_model_id, task_dropdown, local_only_mode]
    model_change_outputs = [model_info, maker_code, api_code, api_curl]
    model_dropdown.change(on_model_change, model_change_inputs, model_change_outputs)
    custom_model_id.change(on_model_change, model_change_inputs, model_change_outputs)
    generate_maker_code_btn.click(on_model_change, model_change_inputs, model_change_outputs)

    def update_local_only_controls(local_only, active_dataset, validation_split):
        online_enabled = not bool(local_only)
        clear_remote_dataset = bool(
            local_only and active_dataset and not os.path.isfile(str(active_dataset))
        )
        if clear_remote_dataset:
            dataset_status_update = gr.update(
                value="The previously selected Hub dataset was cleared. Upload a local dataset file to continue."
            )
            dataset_preview_update = None
            dataset_code_update = ""
            quality_update = dataset_quality_html(None, validation_split)
        else:
            dataset_status_update = gr.update()
            dataset_preview_update = gr.update()
            dataset_code_update = gr.update()
            quality_update = gr.update()
        return (
            gr.update(
                value="",
                interactive=online_enabled,
                placeholder="organization/dataset-name" if online_enabled else "Disabled while local-only mode is on",
            ),
            gr.update(value=False, interactive=online_enabled),
            gr.update(visible=False, value=""),
            None if clear_remote_dataset else gr.update(),
            dataset_status_update,
            dataset_preview_update,
            dataset_code_update,
            quality_update,
        )

    local_only_mode.change(
        update_local_only_controls,
        [local_only_mode, dataset_path, split_slider],
        [
            hf_dataset_input, push_hub, hub_id, dataset_path,
            data_status, data_preview, data_code, data_quality_report,
        ],
        queue=False,
    )

    def on_scratch_change(arch):
        arch_id = str(arch or "").split(" - ")[0]
        info = get_arch_info(arch_id)
        info_html = f"""
        <div class='card'>
          <div style='font-weight:750;color:#e6edf7;'>{escape(arch_id)} · {escape(str(info['params']))} parameters</div>
          <div class='run-specs'>
            <div><span>Layers</span><b>{info['layers']}</b></div>
            <div><span>Hidden size</span><b>{info['hidden']}</b></div>
            <div><span>Heads</span><b>{info['heads']}</b></div>
            <div><span>Vocab preset</span><b>{info['vocab']}</b></div>
          </div>
          <div style='font-size:12px;color:#91a1b8;margin-top:10px;'>{escape(str(info.get('desc', 'Custom architecture settings.')))}</div>
        </div>
        """
        if arch_id == "custom":
            return info_html, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
        return (
            info_html,
            gr.update(value=info["layers"]),
            gr.update(value=info["hidden"]),
            gr.update(value=info["heads"]),
            gr.update(value=info["intermediate"]),
            gr.update(value=info["vocab"]),
        )

    scratch_arch.change(
        on_scratch_change,
        [scratch_arch],
        [scratch_arch_info, scratch_layers, scratch_hidden, scratch_heads, scratch_inter, scratch_vocab],
    )

    def safe_float(value, default=2e-4):
        try:
            return float(value)
        except (TypeError, ValueError):
            try:
                return float(str(value).split(" - ")[0].strip().split()[0])
            except (TypeError, ValueError, IndexError):
                return default

    def scratch_wrapper(*args):
        architecture = str(args[1]).split(" - ")[0]
        config = {
            "model_name": args[0],
            "architecture": architecture,
            "num_layers": int(args[2]),
            "hidden_size": int(args[3]),
            "num_heads": int(args[4]),
            "intermediate_size": int(args[5]),
            "vocab_size": int(args[6]),
            "context_length": int(args[7]),
            "tokenizer_type": str(args[8]).split(" - ")[0],
            "train_tokenizer": bool(args[9]),
            "epochs": int(args[11]),
            "batch_size": int(args[12]),
            "lr": safe_float(args[13]),
            "dataset_path": args[10],
            "deduplicate": bool(args[14]) if len(args) > 14 else False,
            "local_only": bool(args[15]) if len(args) > 15 else True,
        }
        logs = []
        points = []
        status = "Preparing the tokenizer and model…"
        source_code = generate_scratch_code(config)
        simulation_notice_shown = False
        try:
            for update in train_from_scratch(config, args[10]):
                simulated = bool(update.get("SIMULATED"))
                if update.get("log") and not simulated:
                    logs.append(update["log"])
                if simulated and not simulation_notice_shown:
                    logs.append("Demo simulation only: the fallback below is not model training and its values are not measured metrics.")
                    simulation_notice_shown = True
                if update.get("metrics") and not simulated:
                    metrics = update["metrics"]
                    if metrics.get("train_loss") is not None:
                        points.append({"step": metrics.get("step", 0), "loss": metrics["train_loss"], "type": "Train"})
                    if metrics.get("val_loss") is not None:
                        points.append({"step": metrics.get("step", 0), "loss": metrics["val_loss"], "type": "Validation"})
                if update.get("error"):
                    status = "Run failed"
                    logs.append(f"Error: {update['error']}")
                    yield "\n".join(logs[-100:]), status, pd.DataFrame(points), source_code
                    return
                if update.get("finished"):
                    if update.get("SIMULATED"):
                        status = "Demo simulation only · no model was trained or saved"
                        logs.append("Install PyTorch and the optional training dependencies to run real from-scratch training.")
                    else:
                        status = "From-scratch training completed"
                        logs.append(f"Checkpoint saved to {update.get('model_dir', './scratch_models')}")
                    yield "\n".join(logs[-100:]), status, pd.DataFrame(points), source_code
                    return
                if update.get("phase") == "tokenizer":
                    status = f"Tokenizer setup · step {update.get('step', 0)}/{update.get('total', 0)}"
                elif update.get("SIMULATED"):
                    status = "Demo simulation only · no training run is active"
                elif update.get("metrics"):
                    metrics = update["metrics"]
                    loss = metrics.get("train_loss")
                    status = f"Training step {metrics.get('step', '—')}/{metrics.get('total_steps', '—')}"
                    if loss is not None:
                        status += f" · train loss {loss:.4f}"
                    if metrics.get("val_loss") is not None:
                        status += f" · validation loss {metrics['val_loss']:.4f}"
                yield "\n".join(logs[-100:]), status, pd.DataFrame(points), source_code
        except Exception as exc:
            status = "Run failed"
            logs.append(f"Error: {str(exc)[:300]}")
            yield "\n".join(logs[-100:]), status, pd.DataFrame(points), source_code

    scratch_train_btn.click(
        scratch_wrapper,
        [scratch_model_name, scratch_arch, scratch_layers, scratch_hidden, scratch_heads,
         scratch_inter, scratch_vocab, scratch_context, scratch_tok_type, scratch_train_tok,
         dataset_path, scratch_epochs, scratch_batch, scratch_lr, deduplicate_data, local_only_mode],
        [scratch_logs, scratch_status, scratch_plot, scratch_code],
    )

    # Data events - Super simple
    load_data_btn.click(load_data, [file_upload, hf_dataset_input, split_slider, local_only_mode], [data_preview, data_status, data_code, data_quality_report, dataset_path])
    sample_data_btn.click(load_sample_data, [], [data_preview, data_status, data_code, data_quality_report, dataset_path])
    
    # Training event: choices map directly into the backend's actual configuration.
    train_btn.click(
        training_flow,
        [
            model_dropdown, custom_model_id, task_dropdown, dataset_path, split_slider,
            epochs, batch_size, grad_accum, lr, training_method,
            lora_r, lora_alpha, lora_dropout, use_dora, use_neftune, use_packing,
            use_rs_lora, use_flash, use_grad_checkpoint, precision, optimizer, max_seq_len,
            use_early_stopping, early_stop_patience, deduplicate_data, local_only_mode,
        ],
        [
            train_logs, train_plot, train_status, gpu_stats, run_config_card,
            train_results, train_code, training_summary, trained_checkpoint_path,
        ],
    )

    refresh_results_btn.click(load_results, [], [results_display, results_plot, results_json, history_json])
    
    # Test events - ULTRA SIMPLE - COMPATIBLE WITH ALL GRADIO VERSIONS (3,4,5,6) - FIX TEXT DISPLAY BUG
    def chat_wrapper(message, history, temp, top_p, top_k, max_tokens, rep_penalty, model_type, model_choice=MODELS[0], custom_id="", checkpoint_path=None, local_only=True):
        """Stream a response from the selected base, fine-tuned, or scratch model."""
        def extract_text(content):
            if isinstance(content, str):
                return content
            if isinstance(content, dict):
                return str(content.get("text", content.get("content", content)))
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        parts.append(str(item.get("text", item.get("content", item))))
                    elif item is not None:
                        parts.append(str(item))
                return " ".join(parts)
            return "" if content is None else str(content)

        message = extract_text(message).strip()
        history = history or []
        model_id = model_id_from_choice(model_choice, custom_id)
        if not message:
            yield history, ""
            return
        if not model_id:
            yield history + [{"role": "assistant", "content": "Enter a valid model ID or local model folder in the Base model tab first."}], ""
            return

        clean_history = []
        for item in history:
            if isinstance(item, dict) and "role" in item and "content" in item:
                clean_history.append({
                    "role": str(item["role"]),
                    "content": extract_text(item["content"]),
                })
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                user_text, assistant_text = item
                if user_text:
                    clean_history.append({"role": "user", "content": extract_text(user_text)})
                if assistant_text:
                    clean_history.append({"role": "assistant", "content": extract_text(assistant_text)})

        messages = clean_history + [{"role": "user", "content": message}]
        selection = str(model_type or "").lower()
        if "compare" in selection:
            selected_models = [("base", "Base model"), ("finetuned", "Fine-tuned checkpoint")]
        elif "scratch" in selection:
            selected_models = [("scratch", "From-scratch model")]
        elif "base" in selection or "original" in selection:
            selected_models = [("base", "Base model")]
        else:
            selected_models = [("finetuned", "Fine-tuned checkpoint")]

        def as_float(value, default):
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        def as_int(value, default):
            try:
                return int(float(value))
            except (TypeError, ValueError):
                return default

        config = {
            "temperature": as_float(temp, 0.7),
            "top_p": as_float(top_p, 0.9),
            "top_k": as_int(top_k, 40),
            "max_tokens": as_int(max_tokens, 150),
            "repetition_penalty": as_float(rep_penalty, 1.1),
            "local_only": bool(local_only),
        }
        responses = {kind: "" for kind, _ in selected_models}
        labels = dict(selected_models)

        try:
            for kind, _label in selected_models:
                generation_args = {
                    "history": clean_history,
                    "model_type": kind,
                    "base_model_id": model_id,
                }
                if checkpoint_path:
                    generation_args["model_path"] = checkpoint_path
                for chunk in generate_response(message, config, **generation_args):
                    responses[kind] += extract_text(chunk)
                    if len(selected_models) == 1:
                        assistant_text = responses[kind]
                    else:
                        assistant_text = (
                            f"### {labels['base']}\n{responses['base']}\n\n"
                            f"### {labels['finetuned']}\n{responses['finetuned']}"
                        )
                    yield messages + [{"role": "assistant", "content": assistant_text}], ""

            if not any(responses.values()):
                yield messages + [{
                    "role": "assistant",
                    "content": "⚠️ The model returned no text. Check that a checkpoint is available and try again.",
                }], ""
        except Exception as exc:
            error_text = f"⚠️ Could not generate a response: {str(exc)[:300]}"
            yield messages + [{"role": "assistant", "content": error_text}], ""

    chat_inputs = [chat_input, chatbot, temp_slider, top_p_slider, top_k_slider, max_tokens_slider, rep_penalty, model_type_test, model_dropdown, custom_model_id, trained_checkpoint_path, local_only_mode]
    chat_btn.click(chat_wrapper, chat_inputs, [chatbot, chat_input])
    chat_input.submit(chat_wrapper, chat_inputs, [chatbot, chat_input])
    clear_chat.click(lambda: ([], ""), None, [chatbot, chat_input])
    
    def batch_wrapper(file, temp, max_tokens, model_type, model_choice, custom_id, checkpoint_path, local_only=True):
        if file is None:
            return None, "Upload a CSV file with prompt-like examples first.", "No batch run started."
        model_id = model_id_from_choice(model_choice, custom_id)
        if not model_id:
            return None, "Select a model or enter a custom model ID/local folder.", "No batch run started."
        try:
            csv_path = str(getattr(file, "name", file))
            dataframe = pd.read_csv(csv_path)
            prompt_column = next(
                (column for column in ("prompt", "text", "input", "question", "instruction") if column in dataframe.columns),
                dataframe.columns[0] if len(dataframe.columns) else None,
            )
            if prompt_column is None:
                return None, "The CSV has no columns to use as prompts.", "No batch run started."
            prompts = dataframe[prompt_column].dropna().astype(str).tolist()[:100]
            selection = str(model_type or "").lower()
            if "compare" in selection:
                variants = [("base", "Base model"), ("finetuned", "Fine-tuned checkpoint")]
            elif "scratch" in selection:
                variants = [("scratch", "From-scratch model")]
            elif "base" in selection or "original" in selection:
                variants = [("base", "Base model")]
            else:
                variants = [("finetuned", "Fine-tuned checkpoint")]

            results = []
            for kind, label in variants:
                model_results = batch_inference(
                    prompts,
                    {
                        "temperature": float(temp),
                        "max_tokens": int(max_tokens),
                        "model_type": kind,
                        "model_path": checkpoint_path,
                        "local_only": bool(local_only),
                    },
                    base_model_id=model_id,
                )
                for row in model_results:
                    results.append({"model": label, **row})
            if not results:
                return pd.DataFrame(), "No non-empty prompts were found in the selected column.", "0 responses processed."
            result_frame = pd.DataFrame(results)
            modes = sorted({row.get("mode", "unknown") for row in results})
            latencies = [float(row.get("time", "0s").removesuffix("s")) for row in results]
            average_latency = sum(latencies) / len(latencies) if latencies else 0.0
            mode_label = ", ".join(modes)
            response_count = len(results)
            details = (
                f"Processed {len(prompts)} prompts across {len(variants)} model selection(s) "
                f"({response_count} responses). Column: '{prompt_column}'. "
                f"Response mode: {mode_label}. Average measured response time: {average_latency:.2f}s."
            )
            if "demo" in modes:
                details += " Demo responses are placeholders and are not evaluation results."
            unavailable_count = sum(row.get("mode") == "unavailable" for row in results)
            if unavailable_count:
                details += (
                    f" {unavailable_count} response(s) were unavailable; strict local-only mode "
                    "did not substitute demo output. Check the local model, checkpoint, and runtime."
                )
            status = f"Completed · {response_count} responses · {model_id}"
            if unavailable_count:
                status += f" · {unavailable_count} unavailable"
            return result_frame, details, status
        except Exception as exc:
            return None, f"Batch failed: {str(exc)[:300]}", "Run failed. Check the file format and runtime log."

    batch_btn.click(
        batch_wrapper,
        [batch_file, temp_slider, max_tokens_slider, model_type_test, model_dropdown, custom_model_id, trained_checkpoint_path, local_only_mode],
        [batch_results, batch_metrics, batch_status],
    )
    
    # Export events - WITH DIRECT GGUF DOWNLOAD BUTTON!
    def toggle_hub(push):
        return gr.update(visible=push)
    push_hub.change(toggle_hub, [push_hub], [hub_id])
    
    def export_wrapper(formats, push_hub, hub_id, gguf_quant, model_choice, custom_id, checkpoint_path, local_only=True):
        if not formats:
            return (
                "Select at least one export format.", pd.DataFrame(), "", "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False), gr.update(visible=False),
            )
        model_id = model_id_from_choice(model_choice, custom_id)
        if not model_id:
            return (
                "Select a valid base model before exporting.", pd.DataFrame(), "", "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False), gr.update(visible=False),
            )
        gguf_file_name = f"model-{gguf_quant}.gguf"
        export_config = {
            "formats": formats,
            "push_to_hub": bool(push_hub),
            "local_only": bool(local_only),
            "hub_model_id": hub_id,
            "ollama_gguf": gguf_file_name,
        }
        result = export_model(
            export_config,
            checkpoint_path=checkpoint_path or "./checkpoints",
            base_model_id=model_id,
        )
        logs = "\n".join(result.get("logs", []))
        results = result.get("results", [])
        result_frame = pd.DataFrame(results)
        codes = generate_export_code(export_config, base_model_id=model_id, checkpoint_path=checkpoint_path or "./checkpoints")
        artifact_paths = {row.get("format"): row.get("path") for row in results if row.get("path")}
        gguf_path = next((path for kind, path in artifact_paths.items() if str(kind).startswith("gguf_")), None)
        modelfile_path = artifact_paths.get("ollama")
        weights_path = artifact_paths.get("safetensors") or artifact_paths.get("pytorch")

        def download_update(path, label):
            if path and os.path.isfile(path):
                return gr.update(value=path, visible=True, label=label)
            return gr.update(visible=False)

        gguf_btn = download_update(gguf_path, "Download GGUF")
        modelfile_btn = download_update(modelfile_path, "Download Modelfile")
        weights_btn = download_update(weights_path, "Download model weights")
        gguf_file = gr.update(value=gguf_path, visible=True) if gguf_path and os.path.isfile(gguf_path) else gr.update(visible=False)
        return logs, result_frame, codes.get("python", ""), codes.get("ollama", "") + "\n\n" + codes.get("hf", ""), gguf_btn, modelfile_btn, weights_btn, gguf_file

    export_btn.click(
        export_wrapper,
        [export_formats, push_hub, hub_id, gguf_quant, model_dropdown, custom_model_id, trained_checkpoint_path, local_only_mode],
        [export_logs, export_results, export_py_code, export_ollama_code, gguf_download_btn, modelfile_download_btn, safetensors_download_btn, gguf_file_output],
    )
    
    def refresh_exports():
        import os
        files = list_exports()
        df = pd.DataFrame(files) if files else pd.DataFrame([{"file": "No files yet - Export your AI first!"}])
        
        # Check for GGUF file
        gguf_path = None
        modelfile_path = None
        safetensors_path = None
        if os.path.exists("./exports"):
            for f in os.listdir("./exports"):
                if f.endswith(".gguf") and not gguf_path:
                    gguf_path = os.path.join("./exports", f)
                if f == "Modelfile" and not modelfile_path:
                    modelfile_path = os.path.join("./exports", f)
                if ("safetensors" in f or f.endswith(".bin")) and not safetensors_path:
                    safetensors_path = os.path.join("./exports", f)
        
        if gguf_path and os.path.exists(gguf_path):
            gguf_btn = gr.update(value=gguf_path, visible=True, label=f"⬇️ Download {os.path.basename(gguf_path)}")
            gguf_file = gr.update(value=gguf_path, visible=True)
        else:
            gguf_btn = gr.update(visible=False)
            gguf_file = gr.update(visible=False)
        
        if modelfile_path and os.path.exists(modelfile_path):
            modelfile_btn = gr.update(value=modelfile_path, visible=True)
        else:
            modelfile_btn = gr.update(visible=False)
        
        if safetensors_path and os.path.exists(safetensors_path):
            safetensors_btn = gr.update(value=safetensors_path, visible=True)
        else:
            safetensors_btn = gr.update(visible=False)
        
        return df, gguf_btn, modelfile_btn, safetensors_btn, gguf_file
    
    exports_list_btn.click(refresh_exports, None, [export_results, gguf_download_btn, modelfile_download_btn, safetensors_download_btn, gguf_file_output])
    
    def refresh_gpu_fn():
        return gpu_html(), gpu_html()
    refresh_gpu.click(refresh_gpu_fn, None, [gpu_status, gpu_stats])

    # Hyperparameter search
    def tune_wrapper(tune_lr, tune_r, tune_bs, tune_epochs, n_trials, dataset_source, model_choice, custom_id, deduplicate_data=False, local_only=True):
        model_id = model_id_from_choice(model_choice, custom_id)
        search_space = {
            "tune_lr": bool(tune_lr),
            "tune_lora_r": bool(tune_r),
            "tune_batch_size": bool(tune_bs),
            "tune_epochs": bool(tune_epochs),
        }
        if not dataset_source or not model_id:
            message = "Select a base model and load a dataset before running hyperparameter search."
            yield "", pd.DataFrame(), "{}", message, generate_tuning_code(search_space, int(n_trials))
            return
        if local_only and not os.path.isfile(str(dataset_source)):
            message = "Strict local-only mode needs a local dataset file for hyperparameter search."
            yield "", pd.DataFrame(), "{}", message, generate_tuning_code(search_space, int(n_trials))
            return

        base_config = {
            "model_id": model_id,
            "dataset_path": dataset_source,
            "use_lora": True,
            "deduplicate": bool(deduplicate_data),
            "local_only": bool(local_only),
        }
        logs, trial_rows = [], []
        best_loss, best_params = float("inf"), {}
        code = generate_tuning_code(search_space, int(n_trials), base_config=base_config, dataset_path=dataset_source)
        logs.append(f"Starting {int(n_trials)} trial(s) for {model_id}.")
        for update in run_tuning(search_space, int(n_trials), base_config=base_config, dataset_path=dataset_source):
            if update.get("error"):
                message = str(update["error"])
                logs.append(f"Search failed: {message}")
                yield "\n".join(logs), pd.DataFrame(trial_rows), json.dumps(best_params, indent=2), "Search failed", code
                return
            trial = update.get("trial", {})
            is_simulated = bool(update.get("SIMULATED", False))
            if update.get("log"):
                logs.append(update["log"])
            if trial.get("is_best"):
                best_loss = float(trial.get("loss", best_loss))
                best_params = update.get("best_params", {})
            trial_rows.append({
                "Trial": trial.get("trial"),
                "Objective used": trial.get("objective_source", "simulated placeholder" if is_simulated else "training"),
                "Objective": trial.get("loss"),
                "Training loss": trial.get("train_loss"),
                "Validation loss": trial.get("val_loss"),
                "Mode": "Demo placeholder" if is_simulated else "Real training run",
                "Best": "Yes" if trial.get("is_best") else "",
            })
            status = (
                f"Demo-only trial {trial.get('trial', '?')}/{int(n_trials)} — not evaluated on a model"
                if is_simulated
                else f"Trial {trial.get('trial', '?')}/{int(n_trials)} — current best objective {best_loss:.4f}"
            )
            yield "\n".join(logs[-100:]), pd.DataFrame(trial_rows), json.dumps(best_params, indent=2), status, code
            if update.get("finished"):
                break

        if any(row["Mode"] == "Demo placeholder" for row in trial_rows):
            final_status = "Demo placeholders only — install the optional training stack for real trials."
        elif best_params:
            final_status = f"Search complete. Best objective: {best_loss:.4f}. Validate settings with a separate run."
        else:
            final_status = "Search completed without a valid trial. Review the run log."
        logs.append(final_status)
        yield "\n".join(logs[-100:]), pd.DataFrame(trial_rows), json.dumps(best_params, indent=2), final_status, code

    tune_btn.click(
        tune_wrapper,
        [tune_lr, tune_r, tune_bs, tune_epochs, n_trials, dataset_path, model_dropdown, custom_model_id, deduplicate_data, local_only_mode],
        [tune_logs, tune_leaderboard, best_params, tune_status, tune_code],
    )

def _normalize_client_schema(schema):
    """Normalize JSON Schema booleans that gradio-client 1.3 cannot parse."""
    if isinstance(schema, dict):
        for key, value in list(schema.items()):
            if key == "additionalProperties" and isinstance(value, bool):
                # JSON Schema permits true/false here; the pinned client expects
                # an object schema. {} means any value, while {"not": {}} keeps
                # the meaning of false without introducing another boolean.
                schema[key] = {} if value else {"not": {}}
            else:
                _normalize_client_schema(value)
    elif isinstance(schema, list):
        for value in schema:
            _normalize_client_schema(value)


def _client_compatible_config():
    config = _original_get_config_file()
    for component in config.get("components", []):
        _normalize_client_schema(component.get("api_info"))
    return config


# gradio 4.44.1 pins gradio-client 1.3.0, whose API discovery crashes on
# boolean JSON Schema `additionalProperties` emitted by Pydantic. Normalize
# component schemas in /config so external gradio_client.Client instances work.
_original_get_config_file = app.get_config_file
app.get_config_file = _client_compatible_config


def main():
    running_in_colab = is_colab()
    share = _public_share_enabled()
    if running_in_colab and not share:
        raise RuntimeError(
            "Colab cannot access the local Gradio URL. To create a temporary public link, "
            "set GRADIO_SHARE=true in the launch cell. Anyone with the link can use the app; "
            "do not expose private data or credentials."
        )

    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    print("🚀 LLM Forge Studio")
    print(f"📊 {get_gpu_info()['available']}")
    if share:
        print("🌐 Public Gradio share link enabled; treat the URL as public.")
    else:
        print(f"🌐 Local - http://localhost:{port}")
    print("👋 Overview has the workflow quick start.")
    app.launch(server_name=host, server_port=port, share=share, show_error=True)


if __name__ == "__main__":
    main()
