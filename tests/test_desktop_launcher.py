import desktop_launcher


def test_portable_launcher_copies_sample_and_prepares_writable_output_dirs(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "bundle"
    data_dir = tmp_path / "user-data"
    bundle_dir.mkdir()
    (bundle_dir / "sample_data.csv").write_text("instruction,output\n", encoding="utf-8")
    monkeypatch.setenv("LLM_FORGE_HOME", str(data_dir))
    monkeypatch.setattr(desktop_launcher, "_bundle_root", lambda: bundle_dir)

    prepared = desktop_launcher._prepare_user_data_directory()

    assert prepared == data_dir
    assert (data_dir / "sample_data.csv").read_text(encoding="utf-8") == "instruction,output\n"
    for name in ("checkpoints", "exports", "scratch_models"):
        assert (data_dir / name).is_dir()


def test_portable_launcher_does_not_overwrite_user_sample(tmp_path, monkeypatch):
    bundle_dir = tmp_path / "bundle"
    data_dir = tmp_path / "user-data"
    bundle_dir.mkdir()
    data_dir.mkdir()
    (bundle_dir / "sample_data.csv").write_text("bundled", encoding="utf-8")
    (data_dir / "sample_data.csv").write_text("user copy", encoding="utf-8")
    monkeypatch.setenv("LLM_FORGE_HOME", str(data_dir))
    monkeypatch.setattr(desktop_launcher, "_bundle_root", lambda: bundle_dir)

    desktop_launcher._prepare_user_data_directory()

    assert (data_dir / "sample_data.csv").read_text(encoding="utf-8") == "user copy"
