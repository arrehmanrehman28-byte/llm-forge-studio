"""Dataset preview, model metadata, hardware detection, and code-generation helpers."""
import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def safe_name(name: str) -> str:
    """Turn a model id / path into a safe directory name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))[:120]


def deduplicate_training_texts(texts: List[str]) -> Tuple[List[str], int]:
    """Drop repeated examples after whitespace and case normalization."""
    unique_texts = []
    seen = set()
    duplicates_removed = 0
    for text in texts:
        cleaned = str(text or "").strip()
        key = re.sub(r"\s+", " ", cleaned).casefold()
        if not key:
            continue
        if key in seen:
            duplicates_removed += 1
            continue
        seen.add(key)
        unique_texts.append(cleaned)
    return unique_texts, duplicates_removed


DATASET_PREVIEW_LIMIT = 100
CSV_CHUNK_SIZE = 10_000


def _read_csv_training_texts(
    file_path: str,
    encoding: str,
    max_examples: Optional[int] = None,
) -> List[str]:
    """Read CSV text in bounded chunks without constructing a Series per row."""
    texts: List[str] = []
    chunk_size = min(CSV_CHUNK_SIZE, max_examples) if max_examples is not None else CSV_CHUNK_SIZE
    with pd.read_csv(file_path, encoding=encoding, chunksize=chunk_size) as chunks:
        for frame in chunks:
            columns = frame.columns
            for row in frame.itertuples(index=False, name=None):
                text = _row_to_text(dict(zip(columns, row)))
                if text:
                    texts.append(text)
                    if max_examples is not None and len(texts) >= max_examples:
                        return texts
    return texts


def load_training_texts(
    file_path: Optional[str] = None,
    hf_dataset_name: Optional[str] = None,
    deduplicate: bool = False,
    max_examples: Optional[int] = None,
    local_only: bool = True,
) -> Tuple[List[str], str]:
    """
    Load raw training texts from CSV/JSONL/JSON/TXT or a HF dataset.
    Supports instruction/input/output, prompt/completion, text columns, and plain lines.
    When set, max_examples limits how many usable source rows are read.
    Local-only mode is the safe default; pass local_only=False explicitly to use a Hub dataset.
    Returns (list_of_texts, message).
    """
    try:
        if max_examples is not None:
            max_examples = int(max_examples)
            if max_examples < 1:
                raise ValueError("max_examples must be a positive integer")

        texts: List[str] = []
        if hf_dataset_name and hf_dataset_name.strip():
            if local_only:
                return [], "❌ Local-only mode requires a local dataset file; Hugging Face dataset access is disabled."
            from datasets import load_dataset

            dataset_options = {"streaming": True} if max_examples is not None else {}
            dataset = load_dataset(hf_dataset_name.strip(), split="train", **dataset_options)
            for row in dataset:
                text = _row_to_text(row)
                if text:
                    texts.append(text)
                    if max_examples is not None and len(texts) >= max_examples:
                        break
            if not texts:
                return [], f"❌ HF dataset '{hf_dataset_name}' had no usable text"
            source_name = f"HF dataset '{hf_dataset_name}'"
        else:
            if not file_path or not os.path.exists(file_path):
                return [], f"❌ File not found: {file_path or '(none)'}"

            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".csv":
                try:
                    texts = _read_csv_training_texts(file_path, "utf-8", max_examples)
                except UnicodeDecodeError:
                    texts = _read_csv_training_texts(file_path, "latin1", max_examples)
            elif ext == ".jsonl":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        text = _row_to_text(record if isinstance(record, dict) else {})
                        if text:
                            texts.append(text)
                            if max_examples is not None and len(texts) >= max_examples:
                                break
            elif ext == ".json":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    data = json.load(source)
                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict):
                    records = next((value for value in data.values() if isinstance(value, list)), [data])
                else:
                    records = []
                for record in records:
                    text = _row_to_text(record if isinstance(record, dict) else {})
                    if text:
                        texts.append(text)
                        if max_examples is not None and len(texts) >= max_examples:
                            break
            elif ext == ".txt":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    for line in source:
                        text = line.strip()
                        if text:
                            texts.append(text)
                            if max_examples is not None and len(texts) >= max_examples:
                                break
            else:
                return [], f"❌ Unsupported format {ext} - Use CSV, JSONL, JSON or TXT"
            source_name = os.path.basename(file_path)

        if not texts:
            return [], "❌ No usable text found in dataset"
        limit_note = f" (read limit: {max_examples})" if max_examples is not None else ""
        if deduplicate:
            before = len(texts)
            texts, removed = deduplicate_training_texts(texts)
            return texts, (
                f"✅ Loaded {len(texts)} training examples from {source_name} "
                f"(removed {removed} duplicate(s) from {before}){limit_note}."
            )
        return texts, f"✅ Loaded {len(texts)} training examples from {source_name}{limit_note}"
    except Exception as e:
        return [], f"❌ Error loading dataset: {str(e)[:300]}"


def _clean_cell(value: Any) -> str:
    """Convert a scalar dataset cell to text, treating pandas nulls as empty."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        # Lists and nested JSON values can return an array from pandas.isna.
        pass
    return str(value).strip()


def _row_to_text(row: Dict[str, Any]) -> str:
    """Convert common text, instruction, or prompt records into training text."""
    if not isinstance(row, dict):
        return ""
    values = {
        str(key).strip().lower(): _clean_cell(value)
        for key, value in row.items()
    }
    if values.get("text"):
        return values["text"]
    if values.get("instruction") or values.get("input"):
        instruction = values.get("instruction", "")
        input_text = values.get("input", "")
        output = values.get("output", "")
        if not output:
            return ""
        parts = []
        if instruction:
            parts.append(f"### Instruction:\n{instruction}")
        if input_text:
            parts.append(f"### Input:\n{input_text}")
        parts.append(f"### Response:\n{output}")
        return "\n\n".join(parts)
    if values.get("prompt") or values.get("completion"):
        prompt, completion = values.get("prompt", ""), values.get("completion", "")
        return f"{prompt}\n{completion}" if prompt and completion else (completion or prompt)
    if values.get("question") and values.get("answer"):
        return f"### Question:\n{values['question']}\n\n### Answer:\n{values['answer']}"
    return " ".join(value for value in values.values() if value)


def analyze_dataset_preview(dataframe: Optional[pd.DataFrame], split_ratio: float = 0.1) -> Dict[str, Any]:
    """Summarize usable and duplicate examples in the bounded dataset preview."""
    if dataframe is None or dataframe.empty:
        return {
            "preview_rows": 0,
            "usable_examples": 0,
            "blank_or_unusable": 0,
            "duplicate_examples": 0,
            "median_words": 0,
            "mean_words": 0.0,
            "field_mapping": "No preview available",
            "train_preview": 0,
            "validation_preview": 0,
            "split_ratio": 0.0,
            "warnings": ["Load a dataset to inspect its preview."],
        }

    preview = dataframe.head(DATASET_PREVIEW_LIMIT)
    texts = [
        text
        for row in preview.to_dict(orient="records")
        if (text := _row_to_text(row))
    ]
    normalized = [re.sub(r"\s+", " ", text).strip().casefold() for text in texts]
    duplicate_count = len(normalized) - len(set(normalized))
    word_counts = [len(text.split()) for text in texts]
    usable_count = len(texts)
    split_ratio = min(max(float(split_ratio or 0.0), 0.0), 0.5)
    validation_count = (
        min(usable_count - 1, math.ceil(usable_count * split_ratio))
        if usable_count >= 2 and split_ratio > 0
        else 0
    )
    columns = {str(column).strip().lower() for column in preview.columns}
    if "text" in columns:
        field_mapping = "text"
    elif ("instruction" in columns or "input" in columns) and "output" in columns:
        field_mapping = "instruction / input / output"
    elif "prompt" in columns or "completion" in columns:
        field_mapping = "prompt / completion"
    elif {"question", "answer"} <= columns:
        field_mapping = "question / answer"
    else:
        field_mapping = "joined non-empty columns (fallback)"

    warnings = []
    if usable_count == 0:
        warnings.append("No usable training text was found in this preview. Check the field names and empty values.")
    elif usable_count < 20:
        warnings.append("Fewer than 20 usable examples are visible in this preview; this is usually too little to assess model quality.")
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate preview example(s) found after whitespace/case normalization.")
    if usable_count and validation_count == 0 and split_ratio > 0:
        warnings.append("The preview is too small to estimate a held-out validation set.")

    return {
        "preview_rows": len(preview),
        "usable_examples": usable_count,
        "blank_or_unusable": len(preview) - usable_count,
        "duplicate_examples": duplicate_count,
        "median_words": int(pd.Series(word_counts).median()) if word_counts else 0,
        "mean_words": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0.0,
        "field_mapping": field_mapping,
        "train_preview": usable_count - validation_count,
        "validation_preview": validation_count,
        "split_ratio": split_ratio,
        "warnings": warnings,
    }


# Model database with specs - Curated for efficiency
MODEL_DB: Dict[str, Dict[str, Any]] = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "params": "1.1B", "size": "2.2GB", "vram": "4GB (QLoRA) / 6GB Full", 
        "type": "Chat", "context": "2048", "fast": True,
        "description": "Fast 1.1B chat model - Good balance"
    },
    "microsoft/phi-2": {
        "params": "2.7B", "size": "5.4GB", "vram": "6GB (QLoRA) / 10GB Full", 
        "type": "Base", "context": "2048", "fast": True,
        "description": "Microsoft Phi-2 - Strong reasoning"
    },
    "google/gemma-2b": {
        "params": "2B", "size": "4GB", "vram": "5GB (QLoRA) / 8GB Full", 
        "type": "Chat", "context": "8192", "fast": True,
        "description": "Google Gemma 2B - 8k context"
    },
    "meta-llama/Llama-3.2-1B": {
        "params": "1B", "size": "2GB", "vram": "4GB (QLoRA) / 6GB Full", 
        "type": "Chat", "context": "128k", "fast": True,
        "description": "Llama 3.2 1B - 128k context!"
    },
    "Qwen/Qwen2-0.5B-Instruct": {
        "params": "0.5B", "size": "1GB", "vram": "3GB (QLoRA) / 4GB Full", 
        "type": "Instruct", "context": "32k", "fast": True, "recommended": True,
        "description": "Qwen2 0.5B - Fastest, recommended for CPU/Colab T4"
    },
    "mistralai/Mistral-7B-v0.1": {
        "params": "7B", "size": "14GB", "vram": "8GB (QLoRA) / 24GB Full", 
        "type": "Base", "context": "8192", "fast": False,
        "description": "Mistral 7B - Needs 8GB+ VRAM with QLoRA"
    },
    "HuggingFaceTB/SmolLM2-360M": {
        "params": "360M", "size": "720MB", "vram": "2GB (QLoRA) / 3GB Full", 
        "type": "Base", "context": "2048", "fast": True, "recommended": True,
        "description": "SmolLM2 360M - Ultra fast, CPU friendly"
    },
}

def get_gpu_info() -> Dict[str, Any]:
    """Return best-effort CPU/CUDA and PyTorch details for the current process."""
    info: Dict[str, Any] = {
        "has_gpu": False, 
        "gpu_name": "CPU", 
        "total_vram": "N/A", 
        "available": "CPU Mode", 
        "torch_version": "Not installed"
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            info["has_gpu"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            info["total_vram"] = f"{total:.1f} GB"
            info["available"] = f"{info['gpu_name']} - {total:.1f} GB VRAM"
            allocated = torch.cuda.memory_allocated() / 1024**3
            info["allocated"] = f"{allocated:.2f} GB"
        else:
            info["available"] = "CPU Mode (No GPU - Use Qwen 0.5B or tiny-10M, works on CPU!)"
    except ImportError:
        info["available"] = "PyTorch not installed - pip install torch --index-url https://download.pytorch.org/whl/cpu"
    except Exception as e:
        info["available"] = f"CPU Mode (Error: {str(e)[:50]})"
    return info

def get_model_info(model_id: str) -> Dict[str, str]:
    """Get model specs from DB - Returns Unknown if not found"""
    return MODEL_DB.get(model_id, {
        "params": "Unknown", "size": "Unknown", 
        "vram": "8GB+ recommended", "type": "Custom", 
        "context": "Unknown", "fast": False
    })

def load_dataset_auto(
    file_path: Optional[str] = None,
    hf_dataset_name: Optional[str] = None,
    split_ratio: float = 0.2,
    local_only: bool = True,
) -> Tuple[Optional[Any], str]:
    """Load a bounded preview; Hub access requires local_only=False explicitly."""
    limit = DATASET_PREVIEW_LIMIT
    try:
        if hf_dataset_name and hf_dataset_name.strip():
            if local_only:
                return None, "❌ Local-only mode is on; upload a local dataset file instead of using a Hub dataset."
            try:
                from itertools import islice

                from datasets import load_dataset

                dataset = load_dataset(hf_dataset_name.strip(), split="train", streaming=True)
                rows = list(islice(dataset, limit))
                df = pd.DataFrame(rows)
                source_note = f"Streamed up to {len(df)} rows from Hub dataset '{hf_dataset_name}'"
            except Exception as e:
                return None, f"❌ Failed to stream Hub preview: {str(e)[:200]}"
        else:
            if not file_path or not os.path.exists(file_path):
                return None, "⚠️ No dataset file - Upload a local file, or disable local-only mode before using a Hub dataset."

            ext = os.path.splitext(file_path)[1].lower()
            if ext == ".csv":
                try:
                    df = pd.read_csv(file_path, encoding="utf-8", nrows=limit)
                except UnicodeDecodeError:
                    df = pd.read_csv(file_path, encoding="latin1", nrows=limit)
                source_note = f"Read up to {len(df)} CSV preview rows"
            elif ext == ".jsonl":
                rows = []
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    for line in source:
                        if not line.strip():
                            continue
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
                        if len(rows) >= limit:
                            break
                df = pd.DataFrame(rows)
                source_note = f"Read up to {len(df)} valid JSONL preview rows"
            elif ext == ".json":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    data = json.load(source)
                if isinstance(data, list):
                    rows = data[:limit]
                elif isinstance(data, dict):
                    rows = next(
                        (value[:limit] for value in data.values() if isinstance(value, list)),
                        [data],
                    )
                else:
                    rows = []
                df = pd.DataFrame(rows)
                source_note = f"Parsed JSON and selected up to {len(df)} preview rows"
            elif ext == ".txt":
                lines = []
                with open(file_path, "r", encoding="utf-8", errors="ignore") as source:
                    for line in source:
                        text = line.strip()
                        if text:
                            lines.append(text)
                        if len(lines) >= limit:
                            break
                df = pd.DataFrame({"text": lines})
                source_note = f"Read up to {len(df)} non-empty text preview lines"
            else:
                return None, f"❌ Unsupported {ext} - Use CSV, JSONL, JSON, TXT"

        if df is None or df.empty:
            return None, "❌ Dataset empty - Check file"

        columns = ", ".join(str(column) for column in df.columns[:5])
        extra = " Training reads from the selected source." if hf_dataset_name else ""
        message = (
            f"{source_note}; showing at most {limit} rows across {len(df.columns)} columns"
            f" | Columns: {columns}.{extra}"
        )
        return df.head(limit), message

    except Exception as e:
        return None, f"❌ Error loading dataset: {str(e)[:300]} - Try sample_data.csv"

def generate_maker_code(model_id: str, task: str, local_only: bool = True) -> str:
    return f"""# Load a local or cached causal language model with Transformers.
# Check the model card for licensing, supported tasks, and hardware needs.
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = {model_id!r}
task = {task!r}  # The studio currently trains causal language models.
local_files_only = {bool(local_only)!r}

tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=local_files_only)

print(f"Loaded {{model_id}} for {{task}}")
print(f"Parameters: {{sum(parameter.numel() for parameter in model.parameters()):,}}")
"""


def generate_trainer_code(config: Dict) -> str:
    """Generate a script that delegates to the same trainer used by the UI."""
    try:
        from .trainer import get_training_code
    except ImportError:
        from trainer import get_training_code
    return get_training_code(config)
