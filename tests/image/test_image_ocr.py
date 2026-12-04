import json
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from agentkit import cli
from agentkit.image import ocr
from agentkit.image._ocr_warnings import collect_ocr_warnings


@pytest.fixture
def model_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    detector = tmp_path / "det.onnx"
    recognizer = tmp_path / "rec.onnx"
    dictionary = tmp_path / "keys.txt"
    detector.touch()
    recognizer.touch()
    dictionary.write_text("A\n", encoding="utf-8")
    return detector, recognizer, dictionary


@pytest.mark.parametrize(
    ("backend", "save_report", "text"),
    [
        ("rapidocr", False, "Пример"),
        ("rapidocr", False, "Термин Д№S"),
        ("rapidocrlite", True, "Термин Д№S"),
    ],
)
def test_ocr_cli_routes_local_models_and_maps_region_coordinates(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rgba_png: Path,
    tmp_path: Path,
    model_files: tuple[Path, Path, Path],
    backend: str,
    save_report: bool,
    text: str,
) -> None:
    detector, recognizer, dictionary = model_files

    def installed(package: str) -> object:
        if package != backend:
            raise PackageNotFoundError(package)
        return object()

    def run_engine(image: Image.Image, **options: bool) -> SimpleNamespace:
        assert image.mode == "RGB"
        assert image.size == (3, 2)
        assert options == {"use_det": True, "use_cls": False, "use_rec": True}
        return SimpleNamespace(
            txts=(text,),
            scores=(0.9,),
            boxes=[[[0, 0], [2.4, 0], [2.4, 1.2], [0, 1.2]]],
        )

    def load_engine(params: dict[str, object]) -> object:
        assert params["Det.model_path"] == str(detector)
        assert params["Rec.model_path"] == str(recognizer)
        assert params["Rec.rec_keys_path"] == str(dictionary)
        assert params["Rec.rec_img_shape"] == [3, 48, 640]
        assert params["Global.use_cls"] is False
        return run_engine

    monkeypatch.setattr(ocr, "distribution", installed)
    monkeypatch.setattr(
        ocr, "import_module", lambda _: SimpleNamespace(RapidOCR=load_engine)
    )
    report = tmp_path / "out" / "text.json"
    args = [
        "agentkit",
        "image",
        "ocr",
        str(rgba_png),
        "--det-model",
        str(detector),
        "--rec-model",
        str(recognizer),
        "--dict",
        str(dictionary),
        "--region",
        "1,0,4,2",
        "--rec-size",
        "640",
        "48",
    ]
    if save_report:
        args.extend(("--backend", backend, "--out", str(report)))
    monkeypatch.setattr(sys, "argv", args)

    cli.main()

    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    if save_report:
        assert result == {"status": "ok", "backend": backend, "output": str(report)}
        result = json.loads(report.read_text(encoding="utf-8"))
    expected: dict[str, object] = {
        "status": "ok",
        "backend": backend,
        "text": text,
        "lines": [{"text": text, "confidence": 0.9, "box": [1, 0, 4, 2]}],
    }
    if text == "Термин Д№S":
        expected["warnings"] = [
            {"line": 1, "code": "embedded_number_sign", "text": "Д№S"}
        ]
    assert result == expected


def test_ocr_warnings_flag_suspicious_fragments_instead_of_entire_mixed_lines() -> None:
    lines = [
        "IP-адрес и Cisco Packet Tracer. ГОСТ № 123, дом№5. 下载 Windows",
        "Настройка I\u0420-сети для VLA№1",
        "Фамилия.\u0422.A и Имярек \u041e.A.",
        "A. Пример и Участник \u0422. \u0410.",
        "Д№S и R2Iв\u04451",
    ]

    assert collect_ocr_warnings(lines) == [
        {"line": 2, "code": "mixed_script", "text": "I\u0420"},
        {"line": 2, "code": "embedded_number_sign", "text": "VLA№1"},
        {"line": 3, "code": "mixed_initials", "text": "Фамилия.\u0422.A"},
        {"line": 3, "code": "mixed_initials", "text": "Имярек \u041e.A."},
        {"line": 4, "code": "mixed_initials", "text": "A. Пример"},
        {"line": 5, "code": "mixed_script", "text": "R2Iв\u04451"},
        {"line": 5, "code": "embedded_number_sign", "text": "Д№S"},
    ]


@pytest.mark.parametrize("directory", [False, True])
def test_ocr_cli_reuses_engine_and_reports_failed_images(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    rgb_png: Path,
    tmp_path: Path,
    model_files: tuple[Path, Path, Path],
    directory: bool,
) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    a, b = inputs / "a.PNG", inputs / "b.png"
    for path in (a, b):
        path.write_bytes(rgb_png.read_bytes())
    bad = inputs / "bad.png"
    bad.write_bytes(b"not an image")
    (inputs / "other.txt").touch()

    detector, recognizer, dictionary = model_files
    config = tmp_path / "ocr.json"
    config.write_text(
        json.dumps(
            {
                "default_model": "en",
                "models": {
                    "en": {
                        "backend": "rapidocr",
                        "det_model": detector.name,
                        "rec_model": recognizer.name,
                        "dictionary": dictionary.name,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    def installed(package: str) -> object:
        if package != "rapidocr":
            raise PackageNotFoundError(package)
        return object()

    loads = 0
    reads = 0

    def load_engine(**params: object) -> object:
        nonlocal loads
        loads += 1

        def run_engine(image: Image.Image, **options: bool) -> SimpleNamespace:
            nonlocal reads
            reads += 1
            return SimpleNamespace(
                txts=("Example",),
                scores=(0.9,),
                boxes=[[(0, 0), (1, 0), (1, 1), (0, 1)]],
            )

        return run_engine

    monkeypatch.setattr(ocr, "distribution", installed)
    monkeypatch.setattr(
        ocr, "import_module", lambda _: SimpleNamespace(RapidOCR=load_engine)
    )
    args = ["agentkit", "image", "ocr"]
    sources = [a, b, bad] if directory else [b, bad, a]
    args.extend([str(inputs)] if directory else map(str, sources))
    args.extend(["--config", str(config)])
    output = tmp_path / "batch.json"
    if directory:
        args.extend(["--out", str(output)])
    monkeypatch.setattr(sys, "argv", args)

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1
    assert (loads, reads) == (1, 2)
    captured = capsys.readouterr()
    assert captured.err == ""
    result = json.loads(captured.out)
    summary = {
        "status": "partial",
        "backend": "rapidocr",
        "model": "en",
        "count": 3,
        "failed": 1,
    }
    if directory:
        assert result == {**summary, "output": str(output)}
        result = json.loads(output.read_text(encoding="utf-8"))
    entries = result.pop("results")
    assert result == summary
    assert [entry["source"] for entry in entries] == list(map(str, sources))
    assert [entry["text"] for entry in entries if entry["status"] == "ok"] == [
        "Example",
        "Example",
    ]
    assert "Invalid or unsafe image" in next(
        entry["error"] for entry in entries if entry["status"] == "error"
    )


@pytest.mark.parametrize(
    ("installed", "requested", "message"),
    [
        ((), "auto", "OCR backend missing"),
        (("rapidocr",), "rapidocrlite", "Install AgentKit with [ocr-lite]"),
        (("rapidocr", "rapidocrlite"), "auto", "Both OCR backends share"),
    ],
)
def test_ocr_reports_unavailable_or_conflicting_backends_before_import(
    monkeypatch: pytest.MonkeyPatch,
    rgb_png: Path,
    model_files: tuple[Path, Path, Path],
    installed: tuple[str, ...],
    requested: str,
    message: str,
) -> None:
    def find_package(package: str) -> object:
        if package not in installed:
            raise PackageNotFoundError(package)
        return object()

    def unexpected_import(name: str) -> None:
        pytest.fail(f"OCR imported {name} despite an invalid backend selection")

    monkeypatch.setattr(ocr, "distribution", find_package)
    monkeypatch.setattr(ocr, "import_module", unexpected_import)
    detector, recognizer, dictionary = model_files
    with pytest.raises(ValueError) as error:
        ocr.ocr_image(
            rgb_png,
            backend=requested,
            det_model=detector,
            rec_model=recognizer,
            dictionary=dictionary,
        )
    assert message in str(error.value)
