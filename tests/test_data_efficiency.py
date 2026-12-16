import json
import sys
from types import SimpleNamespace

import pandas as pd

from backend import utils


def test_csv_training_reads_in_chunks_and_respects_example_limit(tmp_path, monkeypatch):
    source = tmp_path / "training.csv"
    pd.DataFrame({"text": [f"example {index}" for index in range(7)]}).to_csv(source, index=False)
    monkeypatch.setattr(utils, "CSV_CHUNK_SIZE", 2)

    texts, message = utils.load_training_texts(str(source), max_examples=3)

    assert texts == ["example 0", "example 1", "example 2"]
    assert "read limit: 3" in message


def test_csv_limit_caps_chunk_size(tmp_path, monkeypatch):
    source = tmp_path / "training.csv"
    pd.DataFrame({"text": [f"example {index}" for index in range(10)]}).to_csv(source, index=False)
    monkeypatch.setattr(utils, "CSV_CHUNK_SIZE", 10_000)
    original_read_csv = utils.pd.read_csv
    requested_chunk_sizes = []

    def tracked_read_csv(*args, **kwargs):
        requested_chunk_sizes.append(kwargs.get("chunksize"))
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(utils.pd, "read_csv", tracked_read_csv)

    texts, _message = utils.load_training_texts(str(source), max_examples=3)

    assert texts == ["example 0", "example 1", "example 2"]
    assert requested_chunk_sizes == [3]


def test_csv_training_falls_back_to_latin1_with_chunked_reader(tmp_path, monkeypatch):
    source = tmp_path / "legacy.csv"
    source.write_bytes(b"text\ncaf\xe9\n")
    monkeypatch.setattr(utils, "CSV_CHUNK_SIZE", 1)

    texts, message = utils.load_training_texts(str(source))

    assert texts == ["café"]
    assert "Loaded 1 training examples" in message


def test_jsonl_training_respects_the_example_limit(tmp_path):
    source = tmp_path / "training.jsonl"
    source.write_text(
        "\n".join(json.dumps({"text": f"row {index}"}) for index in range(500)),
        encoding="utf-8",
    )

    texts, _message = utils.load_training_texts(str(source), max_examples=4)

    assert texts == ["row 0", "row 1", "row 2", "row 3"]


def test_csv_preview_reads_only_the_bounded_number_of_rows(tmp_path, monkeypatch):
    source = tmp_path / "large.csv"
    pd.DataFrame({"text": [f"row {index}" for index in range(250)]}).to_csv(source, index=False)
    original_read_csv = utils.pd.read_csv
    requested_rows = []

    def tracked_read_csv(*args, **kwargs):
        requested_rows.append(kwargs.get("nrows"))
        return original_read_csv(*args, **kwargs)

    monkeypatch.setattr(utils.pd, "read_csv", tracked_read_csv)
    preview, message = utils.load_dataset_auto(file_path=str(source))

    assert len(preview) == utils.DATASET_PREVIEW_LIMIT
    assert requested_rows == [utils.DATASET_PREVIEW_LIMIT]
    assert "preview rows" in message


def test_json_preview_returns_only_the_first_preview_page(tmp_path):
    source = tmp_path / "large.json"
    source.write_text(
        json.dumps([{"text": f"row {index}"} for index in range(250)]),
        encoding="utf-8",
    )

    preview, message = utils.load_dataset_auto(file_path=str(source))

    assert len(preview) == utils.DATASET_PREVIEW_LIMIT
    assert preview.iloc[0]["text"] == "row 0"
    assert preview.iloc[-1]["text"] == f"row {utils.DATASET_PREVIEW_LIMIT - 1}"
    assert "Parsed JSON" in message


def test_txt_and_jsonl_previews_stop_at_the_preview_limit(tmp_path):
    txt_source = tmp_path / "large.txt"
    txt_source.write_text("\n".join(f"line {index}" for index in range(250)), encoding="utf-8")
    jsonl_source = tmp_path / "large.jsonl"
    jsonl_source.write_text(
        "\n".join(json.dumps({"text": f"row {index}"}) for index in range(250)),
        encoding="utf-8",
    )

    txt_preview, _ = utils.load_dataset_auto(file_path=str(txt_source))
    jsonl_preview, _ = utils.load_dataset_auto(file_path=str(jsonl_source))

    assert len(txt_preview) == utils.DATASET_PREVIEW_LIMIT
    assert len(jsonl_preview) == utils.DATASET_PREVIEW_LIMIT


def test_hub_preview_streams_only_the_bounded_page(monkeypatch):
    calls = []

    def load_dataset(dataset_name, **kwargs):
        calls.append((dataset_name, kwargs))
        return ({"text": f"row {index}"} for index in range(500))

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    preview, message = utils.load_dataset_auto(
        hf_dataset_name="sample/dataset",
        local_only=False,
    )

    assert len(preview) == utils.DATASET_PREVIEW_LIMIT
    assert calls == [("sample/dataset", {"split": "train", "streaming": True})]
    assert "Streamed up to" in message


def test_limited_hub_training_uses_streaming_and_stops_after_limit(monkeypatch):
    calls = []

    def load_dataset(dataset_name, **kwargs):
        calls.append((dataset_name, kwargs))
        return ({"text": f"row {index}"} for index in range(500))

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    texts, _message = utils.load_training_texts(
        hf_dataset_name="sample/dataset",
        max_examples=5,
        local_only=False,
    )

    assert texts == [f"row {index}" for index in range(5)]
    assert calls == [("sample/dataset", {"split": "train", "streaming": True})]


def test_tuning_loads_its_bounded_dataset_once_for_all_trials(monkeypatch, tmp_path):
    from backend import tuner

    source = tmp_path / "training.txt"
    source.write_text("example", encoding="utf-8")
    loads = []
    trial_data = ["row 0", "row 1"]

    def fake_load_training_texts(**kwargs):
        loads.append(kwargs)
        return trial_data, "loaded test data"

    class Trial:
        def __init__(self, number):
            self.number = number
            self.params = {}
            self.user_attrs = {}
            self.value = None

        def set_user_attr(self, key, value):
            self.user_attrs[key] = value

    class Study:
        def __init__(self):
            self.trials = []

        def optimize(self, objective, n_trials, show_progress_bar):
            for _ in range(n_trials):
                trial = Trial(len(self.trials))
                trial.value = objective(trial)
                self.trials.append(trial)

    study = Study()
    trial_inputs = []

    def fake_trial_loss(params, base_config, dataset_path, texts=None):
        trial_inputs.append(texts)
        return {"objective": 0.75, "train_loss": 0.8, "val_loss": None}

    monkeypatch.setitem(
        sys.modules,
        "optuna",
        SimpleNamespace(create_study=lambda direction: study),
    )
    monkeypatch.setattr(tuner, "load_training_texts", fake_load_training_texts)
    monkeypatch.setattr(tuner, "_real_trial_loss", fake_trial_loss)

    updates = list(
        tuner.run_tuning_real({}, n_trials=3, base_config={}, dataset_path=str(source))
    )

    assert len(updates) == 3
    assert len(loads) == 1
    assert loads[0]["max_examples"] == 256
    assert trial_inputs == [trial_data, trial_data, trial_data]
