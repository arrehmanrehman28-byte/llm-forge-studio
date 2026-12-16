from fastapi.testclient import TestClient

from backend import server, tester, utils


client = TestClient(server.app)


def test_gradio_ui_builds():
    import app as ui

    assert hasattr(ui.app, "launch")
    assert len(ui.MODELS) >= 1


def test_overview_workflow_cards_navigate_to_real_tabs():
    import app as ui

    config = ui.app.get_config_file()
    tabs = next(
        component for component in config["components"]
        if component.get("props", {}).get("elem_id") == "forge-tabs"
    )
    tab_ids = {
        component["props"].get("id")
        for component in config["components"]
        if component.get("type") == "tabitem"
    }
    navigation = [
        dependency for dependency in config["dependencies"]
        if dependency.get("api_name", "").startswith("update_selected_tab")
    ]

    assert tabs["props"]["selected"] == "overview"
    assert {"overview", "base-model", "from-scratch", "dataset", "training", "evaluation", "playground"} <= tab_ids
    assert len(navigation) == 9
    assert all(tabs["id"] in dependency["outputs"] for dependency in navigation)
    assert ui.select_tab("dataset")() == {"selected": "dataset", "__type__": "update"}


def test_gradio_config_schemas_are_gradio_client_compatible():
    import app as ui
    from gradio_client import utils as client_utils

    config = ui.app.get_config_file()
    component_schemas = [
        component["api_info"]
        for component in config["components"]
        if "api_info" in component
    ]

    assert component_schemas
    for schema in component_schemas:
        # Reproduce the schema walk performed by gradio_client.Client while
        # discovering whether component values contain uploaded files.
        client_utils.value_is_file(schema)

        def has_boolean_additional_properties(value):
            if isinstance(value, dict):
                return any(
                    (key == "additionalProperties" and isinstance(child, bool))
                    or has_boolean_additional_properties(child)
                    for key, child in value.items()
                )
            if isinstance(value, list):
                return any(has_boolean_additional_properties(child) for child in value)
            return False

        assert not has_boolean_additional_properties(schema)


def test_colab_notebook_pins_torch_refreshes_clean_checkouts_and_explains_public_link():
    import ast
    import json
    from pathlib import Path

    notebook = json.loads(Path("colab.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")

    code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    for source in code_cells:
        without_magics = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith("%")
        )
        ast.parse(without_magics)
    setup_cell = next(cell for cell in code_cells if "requirements-colab.txt" in cell)
    checkout_cell = next(cell for cell in code_cells if '"git", "status", "--porcelain"' in cell)
    launch_cell = next(cell for cell in code_cells if "%run app.py" in cell)
    backup_cell = next(cell for cell in code_cells if "google.colab import drive" in cell)
    markdown = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    ).lower()

    assert 'torch=={torch_version}' in setup_cell
    assert '"-c",' in setup_cell
    assert 'installed_torch = version("torch")' in setup_cell
    assert '"git", "fetch", "--depth", "1", "origin", SOURCE_REF' in "\n".join(code_cells)
    assert '"git", "status", "--porcelain"' in checkout_cell
    assert 'os.environ["GRADIO_SHARE"] = "true"' in launch_cell
    assert "anyone with that link" in markdown
    assert "shutil.copytree(source, backup_dir / folder)" in backup_cell
    assert "uuid.uuid4()" in backup_cell


def test_local_launch_does_not_create_a_public_link_without_opt_in(monkeypatch):
    import app as ui

    launches = []
    monkeypatch.setattr(ui, "is_colab", lambda: False)
    monkeypatch.setattr(ui, "get_gpu_info", lambda: {"available": "CPU runtime"})
    monkeypatch.setattr(ui.app, "launch", lambda **kwargs: launches.append(kwargs))
    monkeypatch.delenv("GRADIO_SHARE", raising=False)
    monkeypatch.delenv("GRADIO_SERVER_NAME", raising=False)

    ui.main()

    assert len(launches) == 1
    assert launches[0]["share"] is False
    assert launches[0]["server_name"] == "127.0.0.1"


def test_colab_launch_requires_an_explicit_public_link_opt_in(monkeypatch):
    import pytest
    import app as ui

    launches = []
    monkeypatch.setattr(ui, "is_colab", lambda: True)
    monkeypatch.setattr(ui.app, "launch", lambda **kwargs: launches.append(kwargs))
    monkeypatch.delenv("GRADIO_SHARE", raising=False)

    with pytest.raises(RuntimeError, match="GRADIO_SHARE=true"):
        ui.main()

    assert launches == []


def test_explicit_gradio_share_setting_is_forwarded_to_launch(monkeypatch):
    import app as ui

    launches = []
    monkeypatch.setattr(ui, "is_colab", lambda: False)
    monkeypatch.setattr(ui, "get_gpu_info", lambda: {"available": "CPU runtime"})
    monkeypatch.setattr(ui.app, "launch", lambda **kwargs: launches.append(kwargs))
    monkeypatch.setenv("GRADIO_SHARE", "TRUE")

    ui.main()

    assert len(launches) == 1
    assert launches[0]["share"] is True


def test_parse_lr_handles_labeled_and_invalid_values():
    import app as ui

    assert ui.parse_lr("2e-4 - Faster (Recommended)") == 2e-4
    assert ui.parse_lr("not a learning rate") == 2e-4
    assert ui.parse_lr("-1") == 2e-4
    assert ui.parse_lr("nan") == 2e-4


def test_dataset_loader_reads_sample_csv():
    texts, message = utils.load_training_texts("sample_data.csv")

    assert len(texts) == 6
    assert "Loaded 6" in message
    assert "QLoRA" in texts[0]


def test_training_text_conversion_and_preview_report_handle_missing_and_duplicate_rows():
    import pandas as pd

    from backend.scratch import _Pump
    from backend.utils import _row_to_text, analyze_dataset_preview, deduplicate_training_texts

    assert _row_to_text({"Text": "  clean example  ", "Notes": float("nan")}) == "clean example"
    unique, removed = deduplicate_training_texts(["Same  example", "same example", "Another one"])
    assert unique == ["Same  example", "Another one"]
    assert removed == 1
    frame = pd.DataFrame({"Text": ["same  example", "SAME example", None, "different row"]})
    report = analyze_dataset_preview(frame, split_ratio=0.25)

    assert report["preview_rows"] == 4
    assert report["usable_examples"] == 3
    assert report["blank_or_unusable"] == 1
    assert report["duplicate_examples"] == 1
    assert report["validation_preview"] == 1
    assert report["field_mapping"] == "text"
    assert any("duplicate preview" in warning for warning in report["warnings"])


def test_scratch_reader_applies_the_shared_duplicate_filter(tmp_path):
    from backend.scratch import _Pump

    source = tmp_path / "training.txt"
    source.write_text("first example\nFIRST   EXAMPLE\nsecond example\n", encoding="utf-8")

    assert _Pump()._read_texts(str(source), deduplicate=True) == ["first example", "second example"]


def test_sample_dataset_profile_is_explicit_about_its_preview_quality():
    import app as ui

    preview, status, _code, quality, source = ui.load_sample_data()

    assert len(preview) == 6
    assert source == "sample_data.csv"
    assert "workflow checks" in status
    assert "Fewer than 20 usable examples" in quality


def test_batch_demo_timings_are_measured_and_metrics_do_not_fabricate_speed(monkeypatch):
    monkeypatch.setattr(tester, "_have_torch", lambda: False)
    results = tester.batch_inference(["first", "second"], {"local_only": False})

    assert len(results) == 2
    assert all(row["mode"] == "demo" for row in results)
    assert all(row["time"].endswith("s") for row in results)
    metrics = tester.calculate_metrics([row["full_response"] for row in results])
    assert metrics["avg_latency"] == "N/A"
    assert metrics["tokens_per_sec"] == "N/A"
    measured = tester.calculate_metrics(
        [row["full_response"] for row in results],
        latencies=[0.5, 0.5],
    )
    assert measured["avg_latency"] == "0.50s"
    assert measured["tokens_per_sec"] != "N/A"


def test_api_root_and_model_registry():
    root = client.get("/")
    models = client.get("/api/models")
    status = client.get("/api/status")

    assert root.status_code == 200
    assert "/api/generate" in root.json()["endpoints"]
    assert models.status_code == 200
    assert "Qwen/Qwen2-0.5B-Instruct" in models.json()["models"]
    assert status.status_code == 200
    assert "gpu" in status.json()


def test_api_generate_demo_without_torch(monkeypatch):
    monkeypatch.setattr(server, "_have_torch", lambda: False)
    monkeypatch.setattr(
        server,
        "mock_generate",
        lambda prompt, config: f"Demo response for: {prompt}",
    )

    response = client.post("/api/generate", json={"prompt": "hello", "local_only": False})

    assert response.status_code == 200
    payload = response.json()
    assert payload["response"] == "Demo response for: hello"
    assert payload["usage"]["prompt_tokens"] == 1
    assert payload["usage"]["total_tokens"] >= 1


def test_checkpoint_lookup_accepts_direct_adapter_dir(tmp_path):
    checkpoint = tmp_path / "adapter"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert tester._find_checkpoint(str(checkpoint)) == str(checkpoint)


def test_chat_callback_streams_message_history_and_maps_models(monkeypatch):
    import app as ui

    calls = []

    def fake_generate(prompt, config, history=None, model_type="finetuned", base_model_id=None, model_path=None):
        calls.append((model_type, base_model_id, model_path))
        yield "hello"
        yield " world"

    monkeypatch.setattr(ui, "generate_response", fake_generate)
    callback = next(
        fn.fn for fn in ui.app.fns.values()
        if getattr(getattr(fn, "fn", None), "__name__", "") == "chat_wrapper"
    )
    updates = list(
        callback(
            "Hi", [], 0.7, 0.9, 40, 20, 1.1,
            "Compare base and fine-tuned", ui.MODELS[0], "", None,
        )
    )

    assert calls == [
        ("base", "Qwen/Qwen2-0.5B-Instruct", None),
        ("finetuned", "Qwen/Qwen2-0.5B-Instruct", None),
    ]
    assert updates[-1][0][-1]["role"] == "assistant"
    assert "hello world" in updates[-1][0][-1]["content"]
    assert updates[-1][0][-1]["content"].count("hello world") == 2


def test_scratch_fallback_is_marked_and_does_not_claim_saved_model(monkeypatch, tmp_path):
    import builtins

    from backend import scratch

    original_import = builtins.__import__
    model_root = tmp_path / "scratch_models"
    monkeypatch.setattr(scratch, "SCRATCH_DIR", str(model_root))
    monkeypatch.setattr(scratch.time, "sleep", lambda _seconds: None)

    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch intentionally unavailable in smoke test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torch)
    updates = list(scratch.train_from_scratch({"model_name": "demo", "epochs": 1}, "sample_data.csv"))

    assert updates[-1]["SIMULATED"] is True
    assert updates[-1]["finished"] is True
    assert "Simulated only" in updates[-1]["log"]
    assert not (model_root / "demo" / "config.json").exists()


def test_training_without_torch_fails_without_fake_success(monkeypatch, tmp_path):
    import builtins

    from backend import trainer

    original_import = builtins.__import__
    checkpoint_dir = tmp_path / "checkpoints"
    monkeypatch.setattr(trainer, "CHECKPOINT_DIR", str(checkpoint_dir))

    def without_torch(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("torch intentionally unavailable in smoke test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_torch)
    updates = list(trainer.train_model({"epochs": 1}, "sample_data.csv"))

    assert len(updates) == 1
    assert updates[0]["finished"] is True
    assert "torch intentionally unavailable" in updates[0]["error"]
    assert updates[0]["history"] == []
    assert not (checkpoint_dir / "final_info.json").exists()


def test_training_flow_maps_ui_configuration_and_streams_metrics(monkeypatch, tmp_path):
    import app as ui

    captured = {}
    checkpoint = str(tmp_path / "checkpoint")

    def fake_train(config, dataset_path):
        captured.update(config=config, dataset_path=dataset_path)
        yield {
            "metrics": {
                "step": 1,
                "total_steps": 2,
                "train_loss": 1.25,
                "val_loss": 1.5,
                "elapsed": "0m 1s",
                "eta": "0m 1s",
                "steps_per_sec": 1.0,
                "gpu_mem": "CPU mode",
            },
            "log": "Observed training step",
            "history": [],
            "finished": True,
            "save_dir": checkpoint,
            "results": {
                "final_loss": 1.25,
                "best_val_loss": 1.5,
                "total_steps": 2,
                "overfitting": "Not measured",
            },
            "model_id": "team/custom-model",
            "model_mode": "qlora",
        }

    monkeypatch.setattr(ui, "train_model", fake_train)
    monkeypatch.setattr(ui, "gpu_html", lambda: "<div>runtime</div>")
    outputs = list(
        ui.training_flow(
            ui.MODELS[-1], "team/custom-model", "Causal language modeling", "sample_data.csv", 0.2,
            2, 2, 8, "1e-4", "QLoRA 4-bit", 32, 64, 0.1, True, True, True,
            True, False, True, "bf16", "paged_adamw_8bit", 512, True, 3, True,
        )
    )

    assert captured["dataset_path"] == "sample_data.csv"
    assert captured["config"]["model_id"] == "team/custom-model"
    assert captured["config"]["validation_split"] == 0.2
    assert captured["config"]["use_lora"] is True
    assert captured["config"]["use_qlora"] is True
    assert captured["config"]["gradient_checkpointing"] is True
    assert captured["config"]["optimizer"] == "paged_adamw_8bit"
    assert captured["config"]["early_stopping"] is True
    assert captured["config"]["early_stopping_patience"] == 3
    assert captured["config"]["deduplicate"] is True
    assert captured["config"]["local_only"] is True
    assert len(outputs[-1]) == 9
    assert outputs[-1][2].startswith("Completed")
    assert outputs[-1][8] == checkpoint
    assert set(outputs[-1][1]["series"]) == {"Train", "Validation"}


def test_dataset_upload_takes_precedence_over_hub_textbox(monkeypatch):
    import app as ui
    import pandas as pd

    calls = []

    def fake_load(file_path, dataset_id, split, local_only=True):
        calls.append((file_path, dataset_id, split, local_only))
        return pd.DataFrame({"text": ["example"]}), "Preview ready"

    monkeypatch.setattr(ui, "load_dataset_auto", fake_load)
    preview, status, code, quality, source = ui.load_data("sample_data.csv", "org/ignored-dataset", 0.2)

    assert calls == [("sample_data.csv", None, 0.2, True)]
    assert not preview.empty
    assert "Preview ready" in status
    assert "Dataset quality snapshot" in quality
    assert source == "sample_data.csv"
    assert "read_csv" in code


def test_tuning_runtime_errors_are_not_replaced_with_random_demo_trials(monkeypatch):
    from backend import tuner

    def fail_real_run(*_args, **_kwargs):
        raise RuntimeError("dataset access failed")

    monkeypatch.setattr(tuner, "run_tuning_real", fail_real_run)
    updates = list(
        tuner.run_tuning({}, 2, base_config={"model_id": "org/model"}, dataset_path="dataset.csv")
    )

    assert len(updates) == 1
    assert updates[0]["error"] == "dataset access failed"
    assert "SIMULATED" not in updates[0]


def test_gguf_q4_conversion_runs_quantizer_instead_of_labeling_f16_as_q4(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from backend import exporter

    llama_cpp = tmp_path / "llama.cpp"
    llama_cpp.mkdir()
    (llama_cpp / "convert_hf_to_gguf.py").write_text("", encoding="utf-8")
    quantizer = llama_cpp / "llama-quantize"
    quantizer.write_text("", encoding="utf-8")
    monkeypatch.setattr(exporter, "_ensure_llama_cpp", lambda **_kwargs: str(llama_cpp))
    calls = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        if "--outfile" in command:
            from pathlib import Path

            Path(command[command.index("--outfile") + 1]).write_text("f16", encoding="utf-8")
        else:
            (tmp_path / "model-q4.gguf").write_text("q4", encoding="utf-8")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(exporter.subprocess, "run", fake_run)
    output = exporter._convert_gguf(
        "./exports/final-model", str(tmp_path / "model-q4.gguf"), "q4"
    )

    assert output.endswith("model-q4.gguf")
    assert calls[0][calls[0].index("--outtype") + 1] == "f16"
    assert calls[1][-1] == "Q4_K_M"
    assert not (tmp_path / "model-q4.gguf.f16.tmp.gguf").exists()


def test_generated_model_and_training_examples_are_valid_python():
    from backend.utils import generate_maker_code
    from backend.scratch import generate_scratch_code
    from backend.tuner import generate_tuning_code
    from backend.trainer import get_training_code

    examples = [
        generate_maker_code("org/model", "Causal language modeling"),
        generate_scratch_code({"architecture": "tiny-10M", "dataset_path": "sample_data.csv"}),
        generate_tuning_code({"tune_lr": True}, 2, {"model_id": "org/model"}, "sample_data.csv"),
        get_training_code({"model_id": "org/model", "dataset_path": "sample_data.csv"}),
    ]

    for example in examples:
        compile(example, "<generated-code>", "exec")
    assert "BitsAndBytesConfig" not in examples[0]
    assert "train_and_eval" not in examples[2]


def test_batch_compare_runs_base_and_checkpoint_for_each_prompt(monkeypatch, tmp_path):
    import app as ui

    upload = tmp_path / "prompts.csv"
    upload.write_text("prompt\nfirst question\nsecond question\n", encoding="utf-8")
    calls = []

    def fake_batch(prompts, config, base_model_id):
        calls.append((config["model_type"], base_model_id, list(prompts)))
        return [
            {
                "id": index,
                "prompt": prompt,
                "response": f"response from {config['model_type']}",
                "full_response": f"response from {config['model_type']}",
                "time": "0.10s",
                "mode": "real",
            }
            for index, prompt in enumerate(prompts, start=1)
        ]

    monkeypatch.setattr(ui, "batch_inference", fake_batch)
    callback = next(
        block_fn.fn for block_fn in ui.app.fns.values()
        if getattr(getattr(block_fn, "fn", None), "__name__", "") == "batch_wrapper"
    )
    results, details, status = callback(
        str(upload), 0.7, 80, "Compare base and fine-tuned",
        ui.MODELS[0], "", None,
    )

    assert [call[0] for call in calls] == ["base", "finetuned"]
    assert len(results) == 4
    assert set(results["model"]) == {"Base model", "Fine-tuned checkpoint"}
    assert "4 responses" in details
    assert status.startswith("Completed")


def test_scratch_ui_does_not_plot_demo_metrics(monkeypatch):
    import app as ui

    captured = {}

    def simulated(config, _dataset):
        captured.update(config=config)
        yield {
            "metrics": {"step": 1, "train_loss": 9.0, "val_loss": 9.2},
            "log": "Synthetic loss value",
            "SIMULATED": True,
        }
        yield {"log": "Simulated only", "finished": True, "SIMULATED": True}

    monkeypatch.setattr(ui, "train_from_scratch", simulated)
    callback = next(
        block_fn.fn for block_fn in ui.app.fns.values()
        if getattr(getattr(block_fn, "fn", None), "__name__", "") == "scratch_wrapper"
    )
    outputs = list(callback(
        "demo", "tiny-10M - ~10M parameters", 4, 256, 4, 1024,
        10000, 1024, "BPE", True, "sample_data.csv", 1, 1, "3e-4", True,
    ))
    logs, status, plot, _code = outputs[-1]

    assert captured["config"]["deduplicate"] is True
    assert "not measured metrics" in logs
    assert "no model was trained or saved" in status
    assert plot.empty


def test_tuning_ui_passes_duplicate_filter_setting_to_trials(monkeypatch):
    import app as ui

    captured = {}

    def fake_tuning(_space, _trials, base_config=None, dataset_path=None):
        captured.update(config=base_config, dataset_path=dataset_path)
        yield {
            "trial": {
                "trial": 1,
                "loss": 1.0,
                "train_loss": 1.1,
                "val_loss": 1.0,
                "objective_source": "validation",
                "is_best": True,
            },
            "best_params": {"lr": 0.0002},
            "log": "Trial complete",
            "finished": True,
        }

    monkeypatch.setattr(ui, "run_tuning", fake_tuning)
    outputs = list(
        ui.tune_wrapper(True, True, False, False, 2, "sample_data.csv", ui.MODELS[0], "", True)
    )

    assert captured["config"]["deduplicate"] is True
    assert captured["dataset_path"] == "sample_data.csv"
    assert outputs[-1][3].startswith("Search complete")


def test_training_summary_contains_only_observed_loss_and_gradient_values():
    from backend.efficiency import get_results_summary

    summary = get_results_summary([
        {"step": 1, "train_loss": 2.0, "grad_norm": 0.8},
        {"step": 2, "train_loss": 1.5, "val_loss": 1.8, "grad_norm": 0.6},
    ])

    assert summary["initial_loss"] == 2.0
    assert summary["final_loss"] == 1.5
    assert summary["best_val_loss"] == 1.8
    assert summary["avg_grad_norm"] == 0.7
    assert summary["data_utilization"] == "N/A (not instrumented)"
