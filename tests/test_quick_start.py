def test_starter_training_config_is_simple_and_keeps_the_selected_model():
    import app as ui

    config = ui.starter_training_config(ui.MODELS[0], "")

    assert config["model_choice"] == ui.MODELS[0]
    assert config["model_id"] == "Qwen/Qwen2-0.5B-Instruct"
    assert config["training_method"] == "LoRA adapters"
    assert config["epochs"] == 1
    assert config["batch_size"] == 1
    assert config["max_seq_len"] == 512
    assert config["lora_rank"] == 8
    assert config["use_checkpointing"] is True
    assert config["precision"] == "auto"


def test_starter_training_config_requires_a_custom_model_id():
    import app as ui

    assert ui.starter_training_config(ui.MODELS[-1], "") is None

    config = ui.starter_training_config(ui.MODELS[-1], "org/custom-model")

    assert config["model_id"] == "org/custom-model"
    assert config["custom_model_id"] == "org/custom-model"


def test_dataset_quick_start_button_is_wired_to_setup_callback():
    import app as ui

    config = ui.app.get_config_file()
    starter_dependencies = [
        dependency
        for dependency in config["dependencies"]
        if dependency.get("api_name") == "apply_starter_training"
    ]
    starter_buttons = [
        component
        for component in config["components"]
        if component.get("type") == "button"
        and component.get("props", {}).get("value") == "Apply beginner setup →"
    ]

    assert len(starter_dependencies) == 1
    assert len(starter_dependencies[0]["inputs"]) == 4
    assert len(starter_dependencies[0]["outputs"]) == 25
    assert len(starter_buttons) == 1
