import json
import sys
from collections.abc import Callable
from pathlib import Path
from subprocess import CompletedProcess

import pytest

from agentkit import cli
from agentkit.image import cli as image_cli
from agentkit.image import ocr_profiles
from agentkit.image.ocr_profiles import load_ocr_profiles

type RunCLI = Callable[..., CompletedProcess[str]]


@pytest.fixture
def profiles_file(tmp_path: Path) -> Path:
    config = tmp_path / "profiles" / "ocr.json"
    config.parent.mkdir()
    data = {
        "default_model": "ru-en",
        "models": {
            "ru-en": {
                "backend": "rapidocr",
                "languages": ["ru", "en"],
                "det_model": "v5/det.onnx",
                "rec_model": "v5/rec.onnx",
                "dictionary": "v5/keys.txt",
                "rec_size": [640, 48],
            },
            "en-tiny": {
                "backend": "rapidocrlite",
                "languages": ["en"],
                "det_model": "tiny/det.onnx",
                "rec_model": "tiny/rec.onnx",
                "dictionary": "tiny/keys.txt",
            },
        },
    }
    config.write_text(json.dumps(data), encoding="utf-8")
    return config


def test_ocr_cli_loads_default_profile_from_explicit_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profiles_file: Path,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["agentkit", "image", "ocr", "screen.png", "--config", str(profiles_file)],
    )

    def recognize(source: str, **options: object) -> dict[str, str]:
        assert source == "screen.png"
        assert options["det_model"] == profiles_file.parent / "v5/det.onnx"
        assert options["rec_model"] == profiles_file.parent / "v5/rec.onnx"
        assert options["dictionary"] == profiles_file.parent / "v5/keys.txt"
        assert options["backend"] == "rapidocr"
        assert options["model"] == "ru-en"
        assert options["rec_size"] == (640, 48)
        return {"status": "ok"}

    monkeypatch.setattr(image_cli, "ocr_image", recognize)

    cli.main()

    assert json.loads(capsys.readouterr().out) == {"status": "ok"}


@pytest.mark.parametrize("editable", [False, True])
def test_ocr_commands_use_installation_config_from_another_directory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profiles_file: Path,
    tmp_path: Path,
    editable: bool,
) -> None:
    installation = tmp_path / "installation"
    if editable:
        package = installation / "src" / "agentkit"
        config = installation / "ocr.json"
    else:
        package = installation / "site-packages" / "agentkit"
        config = package / "ocr.json"
    (package / "image").mkdir(parents=True)
    if editable:
        (installation / "pyproject.toml").touch()
    config.write_bytes(profiles_file.read_bytes())

    working_dir = tmp_path / "elsewhere"
    working_dir.mkdir()
    (working_dir / "ocr.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(working_dir)
    monkeypatch.setattr(
        ocr_profiles, "__file__", str(package / "image" / "ocr_profiles.py")
    )

    def recognize(source: str, **options: object) -> dict[str, str]:
        assert options["rec_model"] == config.parent / "v5" / "rec.onnx"
        return {"status": "ok"}

    monkeypatch.setattr(image_cli, "ocr_image", recognize)
    monkeypatch.setattr(sys, "argv", ["agentkit", "image", "ocr", "screen.png"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"status": "ok"}

    monkeypatch.setattr(sys, "argv", ["agentkit", "image", "ocr-models"])
    cli.main()
    assert json.loads(capsys.readouterr().out)["config"] == str(config)


def test_ocr_cli_explicit_config_model_and_size_override_defaults(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    profiles_file: Path,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentkit",
            "image",
            "ocr",
            "screen.png",
            "--config",
            str(profiles_file),
            "--model",
            "en-tiny",
            "--rec-size",
            "320",
            "48",
        ],
    )

    def recognize(source: str, **options: object) -> dict[str, str]:
        assert source == "screen.png"
        assert options["rec_model"] == profiles_file.parent / "tiny/rec.onnx"
        assert options["backend"] == "rapidocrlite"
        assert options["model"] == "en-tiny"
        assert options["rec_size"] == (320, 48)
        return {"status": "ok"}

    monkeypatch.setattr(image_cli, "ocr_image", recognize)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"status": "ok"}


def test_ocr_models_lists_configured_profiles_without_model_files(
    run_cli: RunCLI, profiles_file: Path
) -> None:
    result = run_cli("image", "ocr-models", "--config", profiles_file)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "status": "ok",
        "config": str(profiles_file),
        "default_model": "ru-en",
        "models": [
            {"name": "ru-en", "backend": "rapidocr", "languages": ["ru", "en"]},
            {"name": "en-tiny", "backend": "rapidocrlite", "languages": ["en"]},
        ],
    }


def test_ocr_cli_rejects_mixing_profile_and_local_files(run_cli: RunCLI) -> None:
    result = run_cli(
        "image", "ocr", "screen.png", "--model", "ru-en", "--det-model", "det.onnx"
    )

    assert result.returncode == 2
    assert "Use --model or local model files" in json.loads(result.stderr)["error"]


def test_ocr_config_rejects_missing_default_profile(profiles_file: Path) -> None:
    data = json.loads(profiles_file.read_text(encoding="utf-8"))
    data["default_model"] = "missing"
    profiles_file.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="default_model must name a configured model"):
        load_ocr_profiles(profiles_file)
