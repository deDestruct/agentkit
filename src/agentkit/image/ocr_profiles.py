import json
from dataclasses import dataclass
from pathlib import Path

from agentkit.image.ocr import OCR_EXTRAS


@dataclass(frozen=True, slots=True)
class OCRProfile:
    det_model: Path
    rec_model: Path
    dictionary: Path
    backend: str
    rec_size: tuple[int, int] | None
    languages: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OCRProfiles:
    path: Path
    default_model: str | None
    models: dict[str, OCRProfile]

    def select(self, name: str | None) -> OCRProfile:
        selected = self.default_model if name is None else name
        if selected is None:
            raise ValueError(
                "No default_model in OCR config. Choose --model or run image ocr-models."
            )
        if selected not in self.models:
            raise ValueError(
                f"OCR model {selected!r} is not configured. Run image ocr-models."
            )
        return self.models[selected]


def _config_path(config: str | Path | None) -> Path:
    if config is not None:
        return Path(config).expanduser().resolve()
    package_dir = Path(__file__).resolve().parents[1]
    source_dir = package_dir.parent
    if source_dir.name == "src" and (source_dir.parent / "pyproject.toml").is_file():
        project_config = source_dir.parent / "ocr.json"
        if project_config.is_file():
            return project_config
    return package_dir / "ocr.json"


def _model_path(folder: Path, value: object, key: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty path string")
    return folder / Path(value).expanduser()


def _read_profile(folder: Path, data: object) -> OCRProfile:
    if not isinstance(data, dict):
        raise ValueError("profile must be an object")

    backend = data.get("backend", "auto")
    if not isinstance(backend, str) or backend not in ("auto", *OCR_EXTRAS):
        raise ValueError(f"backend must be auto, {', '.join(OCR_EXTRAS)}")

    languages = data.get("languages", [])
    if not isinstance(languages, list) or any(
        not isinstance(language, str) or not language.strip() for language in languages
    ):
        raise ValueError("languages must be a list of non-empty language codes")

    rec_size = None
    if "rec_size" in data:
        size = data["rec_size"]
        if (
            not isinstance(size, list)
            or len(size) != 2
            or any(type(value) is not int or value < 1 for value in size)
        ):
            raise ValueError("rec_size must be [width, height] with positive integers")
        rec_size = (size[0], size[1])

    return OCRProfile(
        det_model=_model_path(folder, data.get("det_model"), "det_model"),
        rec_model=_model_path(folder, data.get("rec_model"), "rec_model"),
        dictionary=_model_path(folder, data.get("dictionary"), "dictionary"),
        backend=backend,
        rec_size=rec_size,
        languages=tuple(languages),
    )


def load_ocr_profiles(config: str | Path | None = None) -> OCRProfiles:
    path = _config_path(config)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"OCR config not found: {path}. Pass --config to use a different file."
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid OCR config {path}: {exc}") from exc

    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        raise ValueError(f"OCR config {path} requires a models object")

    models = {}
    for name, profile in data["models"].items():
        if not name.strip():
            raise ValueError(f"OCR config {path} contains an empty model name")
        try:
            models[name] = _read_profile(path.parent, profile)
        except ValueError as exc:
            raise ValueError(f"OCR config {path}, model {name!r}: {exc}") from exc

    default = data.get("default_model")
    if default is not None and (not isinstance(default, str) or default not in models):
        raise ValueError(
            f"OCR config {path}: default_model must name a configured model"
        )
    return OCRProfiles(path, default, models)
