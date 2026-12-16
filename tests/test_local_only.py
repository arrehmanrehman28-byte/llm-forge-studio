import sys
from types import SimpleNamespace

import pytest

from backend import exporter, server, tester, utils


def test_hub_training_data_is_blocked_by_default_without_loading_datasets(monkeypatch):
    calls = []
    fake_datasets = SimpleNamespace(
        load_dataset=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    texts, message = utils.load_training_texts(hf_dataset_name="org/private-data")

    assert texts == []
    assert "local dataset file" in message
    assert calls == []


def test_hub_preview_is_blocked_by_default_without_loading_datasets(monkeypatch):
    calls = []
    fake_datasets = SimpleNamespace(
        load_dataset=lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    preview, message = utils.load_dataset_auto(hf_dataset_name="org/private-data")

    assert preview is None
    assert "Local-only mode" in message
    assert calls == []


def test_model_loader_requests_local_files_by_default_and_only_opts_out_explicitly(monkeypatch):
    calls = []

    class LocalModel:
        def eval(self):
            return self

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("model", model_id, kwargs))
            return LocalModel()

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(("tokenizer", model_id, kwargs))
            return SimpleNamespace(pad_token="<pad>", eos_token="<eos>")

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
        float32="float32",
    )
    fake_transformers = SimpleNamespace(
        AutoModelForCausalLM=AutoModel,
        AutoTokenizer=AutoTokenizer,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(tester, "_have_torch", lambda: True)
    monkeypatch.setattr(tester, "_MODEL_CACHE", {})

    tester._load_model("base", "org/model")
    assert calls[0][2]["local_files_only"] is True
    assert calls[1][2]["local_files_only"] is True

    tester._load_model("base", "org/model", local_only=False)
    assert calls[2][2]["local_files_only"] is False
    assert calls[3][2]["local_files_only"] is False


def test_local_only_generation_reports_cache_miss_instead_of_demo(monkeypatch):
    calls = []
    monkeypatch.setattr(tester, "_have_torch", lambda: True)

    def fail_to_load(kind, model_id, checkpoint_path, local_only=True):
        calls.append((kind, model_id, checkpoint_path, local_only))
        raise FileNotFoundError("weights are not cached")

    monkeypatch.setattr(tester, "_load_model", fail_to_load)
    response = "".join(
        tester.generate_response(
            "private prompt",
            {"local_only": True},
            model_type="base",
            base_model_id="org/model",
        )
    )

    assert calls == [("base", "org/model", None, True)]
    assert "local folder or cache" in response
    assert "Demo response" not in response
    assert "private prompt" not in response


def test_local_only_generation_without_runtime_is_an_unavailable_warning(monkeypatch):
    monkeypatch.setattr(tester, "_have_torch", lambda: False)

    response = "".join(tester.generate_response("private prompt", {"local_only": True}))

    assert "Local-only inference is unavailable" in response
    assert "Demo placeholder" not in response
    assert "private prompt" not in response


def test_local_only_batch_inference_reports_missing_runtime_without_placeholder(monkeypatch):
    monkeypatch.setattr(tester, "_have_torch", lambda: False)

    results = tester.batch_inference(["private prompt"], {"local_only": True})

    assert len(results) == 1
    assert results[0]["mode"] == "unavailable"
    assert "PyTorch and Transformers are not installed" in results[0]["full_response"]
    assert "Demo placeholder" not in results[0]["full_response"]
    assert "private prompt" not in results[0]["full_response"]


def test_local_only_batch_inference_reports_checkpoint_miss_without_placeholder(monkeypatch):
    calls = []
    monkeypatch.setattr(tester, "_have_torch", lambda: True)

    def fail_to_load(kind, model_id, checkpoint_path, local_only=True):
        calls.append(local_only)
        raise FileNotFoundError("weights are not cached")

    monkeypatch.setattr(tester, "_load_model", fail_to_load)

    results = tester.batch_inference(["private prompt"], {"local_only": True})

    assert calls == [True]
    assert results[0]["mode"] == "unavailable"
    assert "local folder or cache" in results[0]["full_response"]
    assert "Demo placeholder" not in results[0]["full_response"]
    assert "private prompt" not in results[0]["full_response"]


def test_local_only_gguf_conversion_will_not_clone_llama_cpp(tmp_path, monkeypatch):
    missing_checkout = tmp_path / "llama.cpp"
    monkeypatch.setattr(exporter, "LLAMA_CPP_DIR", str(missing_checkout))

    def unexpected_network_call(*_args, **_kwargs):
        pytest.fail("local-only export attempted to run git")

    monkeypatch.setattr(exporter.subprocess, "run", unexpected_network_call)

    with pytest.raises(RuntimeError, match="Local-only mode"):
        exporter._ensure_llama_cpp()

    assert not missing_checkout.exists()


def test_local_only_export_blocks_hub_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(exporter, "EXPORT_DIR", str(tmp_path / "exports"))

    class LocalArtifact:
        def save_pretrained(self, _path, **_kwargs):
            return None

    monkeypatch.setattr(
        exporter,
        "_load_trained_model",
        lambda *_args, **_kwargs: {
            "model": LocalArtifact(),
            "tokenizer": LocalArtifact(),
        },
    )

    result = exporter.export_model(
        {"formats": [], "push_to_hub": True, "local_only": True}
    )

    hub_result = next(row for row in result["results"] if row["format"] == "hf_hub")
    assert "Local-only mode is on" in hub_result["status"]
    assert "Skipped Hub upload" in result["logs"][-1]


def test_reference_metrics_do_not_fetch_evaluate_modules_in_local_only_mode(monkeypatch):
    monkeypatch.setattr(tester, "_have_torch", lambda: False)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "evaluate",
        SimpleNamespace(load=lambda *args, **kwargs: calls.append((args, kwargs))),
    )

    metrics = tester.calculate_metrics(
        ["generated"],
        references=["reference"],
        local_only=True,
    )

    assert metrics["rouge1"] == "N/A"
    assert metrics["bleu"] == "N/A"
    assert calls == []


def test_generated_model_and_api_snippets_default_to_local_files_only():
    from backend.utils import generate_maker_code

    model_code = generate_maker_code("./models/local-model", "Causal language modeling")
    api_code = tester.generate_api_code(
        model_path="./checkpoints/adapter",
        base_model_id="./models/local-model",
    )

    assert "local_files_only = True" in model_code
    assert "local_files_only=local_files_only" in model_code
    assert 'local_only = True' in api_code["python"]
    assert '"local_only": local_only' in api_code["python"]
    assert "local_files_only=local_only" in api_code["python"]
    export_examples = exporter.generate_export_code(
        {"local_only": True},
        base_model_id="./models/local-model",
        checkpoint_path="./checkpoints/adapter",
    )
    assert "local_files_only = True" in export_examples["python"]
    assert "Hub upload is disabled" in export_examples["hf"]
    compile(model_code, "<model-code>", "exec")
    compile(api_code["python"], "<api-code>", "exec")
    compile(export_examples["python"], "<export-code>", "exec")


def test_api_requests_default_to_local_only_and_allow_explicit_opt_out(monkeypatch):
    mock_calls = []
    monkeypatch.setattr(server, "_have_torch", lambda: False)

    def fake_placeholder(_prompt, config):
        mock_calls.append(config)
        return "labelled demo placeholder"

    monkeypatch.setattr(server, "mock_generate", fake_placeholder)

    default_response = server.api_generate(server.GenerateRequest(prompt="hello"))
    assert default_response["config"]["local_only"] is True
    assert "Local-only inference is unavailable" in default_response["response"]
    assert "placeholder" not in default_response["response"].lower()
    assert mock_calls == []

    online_response = server.api_generate(
        server.GenerateRequest(prompt="hello", local_only=False)
    )
    assert online_response["config"]["local_only"] is False
    assert online_response["response"] == "labelled demo placeholder"
    assert mock_calls == [{
        "temperature": 0.7,
        "max_tokens": 150,
        "top_p": 0.9,
        "top_k": 40,
        "repetition_penalty": 1.1,
        "local_only": False,
    }]
    assert server.ExportRequest().local_only is True


def test_api_batch_defaults_to_local_only_unavailable_mode(monkeypatch):
    monkeypatch.setattr(tester, "_have_torch", lambda: False)

    response = server.api_batch(server.BatchRequest(prompts=["private prompt"]))

    assert response["count"] == 1
    assert response["results"][0]["mode"] == "unavailable"
    assert "Demo placeholder" not in response["results"][0]["full_response"]


def test_local_api_cors_is_restricted_to_loopback_ui_origins():
    cors = next(
        middleware
        for middleware in server.app.user_middleware
        if middleware.cls.__name__ == "CORSMiddleware"
    )

    assert cors.kwargs["allow_origins"] == [
        "http://localhost:7860",
        "http://127.0.0.1:7860",
    ]
    assert cors.kwargs["allow_credentials"] is False


def test_local_model_folder_can_be_selected_from_the_custom_model_option(tmp_path):
    import app as ui

    model_folder = tmp_path / "model"
    model_folder.mkdir()

    assert ui.MODELS[-1] == "Custom model ID or local folder"
    assert ui.model_id_from_choice(ui.MODELS[-1], str(model_folder)) == str(model_folder)
    assert "Local model directory" in ui.model_html(ui.MODELS[-1], str(model_folder), "causal LM")


def test_local_only_ui_is_default_and_disables_gradio_analytics():
    import app as ui

    config = ui.app.get_config_file()
    local_only_controls = [
        component
        for component in config["components"]
        if component.get("props", {}).get("label") == "Strict local-only mode"
    ]

    assert ui.app.analytics_enabled is False
    assert len(local_only_controls) == 1
    assert local_only_controls[0]["props"]["value"] is True
    assert ui.load_data(None, "org/private-data", 0.1, local_only=True)[0] is None
    assert "local-only mode is on" in ui.load_data(
        None, "org/private-data", 0.1, local_only=True
    )[1].lower()


def test_enabling_local_only_clears_a_previously_selected_hub_dataset(tmp_path):
    import app as ui

    callback = next(
        block_fn.fn for block_fn in ui.app.fns.values()
        if getattr(getattr(block_fn, "fn", None), "__name__", "") == "update_local_only_controls"
    )
    remote_updates = callback(True, "org/private-data", 0.2)

    assert remote_updates[0]["value"] == ""
    assert remote_updates[3] is None
    assert "cleared" in remote_updates[4]["value"].lower()
    assert remote_updates[5] is None
    assert remote_updates[6] == ""

    local_file = tmp_path / "training.txt"
    local_file.write_text("local example", encoding="utf-8")
    local_updates = callback(True, str(local_file), 0.2)

    assert local_updates[3]["__type__"] == "update"
    assert local_updates[4]["__type__"] == "update"
