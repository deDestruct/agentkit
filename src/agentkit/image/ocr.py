import json
import math
from collections.abc import Callable, Iterable, Sequence
from contextlib import nullcontext
from functools import cache
from importlib import import_module
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Protocol, TypedDict, cast

from PIL import Image

from agentkit.image._coordinates import RECTANGLE_ORDER, rectangle_bounds
from agentkit.image._io import (
    INPUT_EXTENSIONS,
    MAX_FILE_SIZE,
    MAX_PIXELS,
    load_single_frame,
    open_image,
    stage_output,
)
from agentkit.image._ocr_warnings import collect_ocr_warnings

OCR_EXTRAS = {"rapidocr": "ocr", "rapidocrlite": "ocr-lite"}
type Region = tuple[int, int, int, int]


class OCRLine(TypedDict):
    text: str
    confidence: float
    box: Region


class _OCRResult(Protocol):
    txts: Sequence[str] | None
    scores: Iterable[float] | None
    boxes: Iterable[Iterable[tuple[float, float]]] | None


type _Engine = Callable[..., _OCRResult]


def _select_backend(requested: str) -> str:
    if requested != "auto" and requested not in OCR_EXTRAS:
        raise ValueError(f"--backend must be auto, {', '.join(OCR_EXTRAS)}")

    installed = []
    for package in OCR_EXTRAS:
        try:
            distribution(package)
        except PackageNotFoundError:
            continue
        installed.append(package)

    if len(installed) > 1:
        raise ValueError(
            "Both OCR backends share the rapidocr module. Install only [ocr] or [ocr-lite]."
        )
    if not installed and requested == "auto":
        raise ValueError(
            "OCR backend missing. Install AgentKit with [ocr] or [ocr-lite]."
        )
    if requested != "auto" and requested not in installed:
        raise ValueError(
            f"OCR backend {requested} missing. Install AgentKit with [{OCR_EXTRAS[requested]}]."
        )
    return installed[0]


def _local_file(value: str | Path, argument: str, suffix: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.suffix.lower() != suffix or not path.is_file():
        raise ValueError(f"{argument} requires a local {suffix} file: {path}")
    return path


def _recognize(
    backend: str,
    image: Image.Image,
    engine: _Engine,
    origin: tuple[int, int],
) -> list[OCRLine]:
    try:
        result = engine(image, use_det=True, use_cls=False, use_rec=True)
        if result.txts is None or len(result.txts) == 0:
            return []
        if result.scores is None or result.boxes is None:
            raise ValueError("OCR did not return scores and boxes")

        width, height = image.size
        left, top = origin
        lines: list[OCRLine] = []
        for text, score, points in zip(
            result.txts, result.scores, result.boxes, strict=True
        ):
            xs, ys = zip(*points, strict=True)
            box = (
                left + min(width, max(0, math.floor(min(xs)))),
                top + min(height, max(0, math.floor(min(ys)))),
                left + min(width, max(0, math.ceil(max(xs)))),
                top + min(height, max(0, math.ceil(max(ys)))),
            )
            confidence = float(score)
            if not math.isfinite(confidence):
                raise ValueError("OCR returned a non-finite confidence score")
            lines.append({"text": text, "confidence": confidence, "box": box})
        return lines
    except Exception as exc:
        raise ValueError(f"{backend} OCR failed: {exc}") from exc


def _image_file(source: Path) -> Path:
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError(f"path must be a regular image file: {source}")
    return source


def _read_image(
    source: Path,
    backend: str,
    get_engine: Callable[[], _Engine],
    region: Region | None,
) -> dict[str, object]:
    with open_image(
        source, max_file_size=MAX_FILE_SIZE, max_pixels=MAX_PIXELS
    ) as image:
        origin = (0, 0)
        if region is not None:
            x1, y1, x2, y2 = region
            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                raise ValueError(f"--region requires {RECTANGLE_ORDER}")
            if x2 > image.width or y2 > image.height:
                raise ValueError(
                    f"--region exceeds image bounds ({rectangle_bounds(image.width, image.height)})"
                )
            origin = (x1, y1)
        load_single_frame(image)
        with (
            (
                image.crop(region) if region is not None else nullcontext(image)
            ) as selected,
            selected.convert("RGB") as pixels,
        ):
            pixels.info.clear()
            lines = _recognize(backend, pixels, get_engine(), origin)

    result: dict[str, object] = {
        "text": "\n".join(line["text"] for line in lines),
        "lines": lines,
    }
    warnings = collect_ocr_warnings(line["text"] for line in lines)
    if warnings:
        result["warnings"] = warnings
    return result


def _read_batch(
    sources: Sequence[Path],
    backend: str,
    get_engine: Callable[[], _Engine],
    region: Region | None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    # A model setup error applies to the whole batch, so report it once.
    get_engine()
    results: list[dict[str, object]] = []
    failed = 0
    for path in sources:
        entry: dict[str, object] = {"source": str(path.absolute())}
        try:
            entry.update(_read_image(_image_file(path), backend, get_engine, region))
        except (OSError, ValueError, TypeError) as exc:
            entry.update(status="error", error=str(exc), type=type(exc).__name__)
            failed += 1
        else:
            entry["status"] = "ok"
        results.append(entry)
    if failed == len(sources):
        status = "error"
    elif failed:
        status = "partial"
    else:
        status = "ok"
    return {"status": status, "count": len(sources), "failed": failed}, results


def ocr_image(
    source: str | Path | Sequence[str | Path],
    *,
    det_model: str | Path,
    rec_model: str | Path,
    dictionary: str | Path,
    backend: str = "auto",
    model: str | None = None,
    region: Region | None = None,
    rec_size: tuple[int, int] | None = None,
    output: str | Path | None = None,
) -> dict[str, object]:
    backend = _select_backend(backend)
    detector = _local_file(det_model, "--det-model", ".onnx")
    recognizer = _local_file(rec_model, "--rec-model", ".onnx")
    dictionary = _local_file(dictionary, "--dict", ".txt")
    parameters: dict[str, object] = {
        "Det.model_path": str(detector),
        "Rec.model_path": str(recognizer),
        "Rec.rec_keys_path": str(dictionary),
        "Global.model_root_dir": str(detector.parent),
        "Global.use_cls": False,
        "Global.log_level": "error",
    }
    if rec_size is not None:
        width, height = rec_size
        if min(width, height) < 1 or width * height > MAX_PIXELS:
            raise ValueError(
                f"--rec-size WIDTH HEIGHT requires positive integers and at most {MAX_PIXELS} pixels"
            )
        parameters["Rec.rec_img_shape"] = [3, height, width]

    @cache
    def get_engine() -> _Engine:
        try:
            return cast(_Engine, import_module("rapidocr").RapidOCR(params=parameters))
        except Exception as exc:
            raise ValueError(f"{backend} OCR failed: {exc}") from exc

    single: Path | None = None
    sources: list[Path] = []
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_dir():
            sources = sorted(
                (
                    child
                    for child in path.iterdir()
                    if child.is_file() and child.suffix.lower() in INPUT_EXTENSIONS
                ),
                key=lambda child: (child.name.casefold(), child.name),
            )
            if not sources:
                raise ValueError(f"Directory contains no supported images: {path}")
        else:
            single = _image_file(path)
    else:
        sources = [Path(path).expanduser() for path in source]
        if not sources:
            raise ValueError("Provide a directory or at least one image path")

    if output is not None:
        requested = Path(output).expanduser()
        output = requested.parent.resolve() / requested.name
        if output.suffix.lower() != ".json":
            raise ValueError("--out must end in .json")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")

    metadata = {"backend": backend}
    if model is not None:
        metadata["model"] = model
    if single is not None:
        summary: dict[str, object] = {"status": "ok", **metadata}
        result = {**summary, **_read_image(single, backend, get_engine, region)}
    else:
        batch, entries = _read_batch(sources, backend, get_engine, region)
        summary = {**metadata, **batch}
        result = {**summary, "results": entries}
    if output is None:
        return result
    with stage_output(output, max_file_size=MAX_FILE_SIZE) as temporary:
        payload = json.dumps(
            result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        temporary.write_text(payload + "\n", encoding="utf-8")
    return {**summary, "output": str(output)}
